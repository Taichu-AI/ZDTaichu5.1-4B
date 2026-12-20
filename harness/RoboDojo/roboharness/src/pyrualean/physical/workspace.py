"""Episode-local evidence and executable measurements; no simulator privileges."""

from __future__ import annotations

import copy
import dis
import hashlib
import inspect
import json
import math
import os
from dataclasses import asdict
from pathlib import Path

from .references import PhysicalReferences
from .runtime import PhysicalExecution


class PhysicalWorkspace(PhysicalReferences, PhysicalExecution):
    """Research substrate, not a success oracle or an autonomous diagnosis policy."""

    def __init__(self, robot, root):
        self._robot = robot
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=False)
        self._decision_gate = os.environ.get("ROBOHARNESS_PHYSICAL_DECISION_GATE", "on")
        if self._decision_gate not in ("on", "off"):
            raise ValueError("ROBOHARNESS_PHYSICAL_DECISION_GATE must be on or off")
        self._init_execution()
        self._epoch = 0
        self._records = {}
        self._claims = {}
        self._models = {}
        self._objects = {}
        self._derived = {}
        self._consumers = {}
        self._save()

    def _save(self):
        data = dict(
            epoch=self._epoch,
            records=self._records,
            claims=self._claims,
            models=self._models,
            programs=self._programs,
            relations=self._relations,
            operations=self._operations,
            objects=self._objects,
            derived=self._derived,
            consumers=self._consumers,
        )
        tmp = self._root / "state.tmp"
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(self._root / "state.json")

    def _event(self, kind, value):
        with (self._root / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(dict(kind=kind, epoch=self._epoch, value=value), allow_nan=False) + "\n"
            )
        self._save()

    def _before_motion(self):
        if self._readonly_depth:
            raise RuntimeError("motion forbidden inside measurement/check callbacks")

    def _motion_attempted(self):
        self._epoch += 1
        active = self._operations.get(self._active_operation, {})
        affects = active.get("affects")
        changed = ["robot:state"]
        for name, claim in self._claims.items():
            objects = self._relations.get(name, {}).get("objects", [])
            if affects is None or not objects or set(objects).intersection(affects):
                claim["status"] = "stale"
                changed.append(f"relation:{name}")
        for name in self._objects:
            if affects is None or name in affects:
                changed.append(f"object:{name}")
        self._invalidate(changed, "relevant motion attempted")
        self._event("motion", {"operation": self._active_operation, "affects": affects})

    def _record_command(self, tool, parameters, values, commands):
        """Store execution evidence, without inferring object relations."""

        def finite(value):
            if isinstance(value, float) and not math.isfinite(value):
                return None
            if isinstance(value, dict):
                return {k: finite(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [finite(v) for v in value]
            return value

        values, commands = finite(values), finite(commands)
        key = f"c{len(self._records):05d}"
        self._records[key] = copy.deepcopy(
            dict(
                kind="command",
                epoch=self._epoch,
                tool=tool,
                parameters=parameters,
                values=values,
                commands=commands,
                operation=self._active_operation,
            )
        )
        self._event("command", {"id": key})
        return key

    def capture(self, label="observation"):
        """Copy current RGB/proprioception. Returns an immutable record ID, not truth."""
        from PIL import Image

        self._assert_writable()
        state = self._robot.state()
        key = f"o{len(self._records):05d}"
        cameras = {}
        for camera in self._robot.CAMERAS:
            path = self._root / f"{key}-{camera}.png"
            Image.fromarray(self._robot.image(camera, step=state.step)).save(path)
            cameras[camera] = path.name
        self._records[key] = dict(
            kind="observation",
            label=str(label),
            epoch=self._epoch,
            step=state.step,
            state=asdict(state),
            images=cameras,
        )
        self._event("capture", {"id": key})
        return key

    def measure(self, label, program, observations):
        """Run your callable on captured RGB/state rows; return a measurement ID.

        program(rows) must return finite JSON-compatible data. RGB arrays are in
        row['images'][camera]. Include validity/limitations; measurements are NOT
        validated truths. Original caller code remains in the normal episode trace.
        """
        import numpy as np
        from PIL import Image

        self._assert_writable()
        if not observations:
            raise ValueError("at least one captured observation is required")
        rows = []
        for key in observations:
            row = copy.deepcopy(self._records[key])
            if row["kind"] != "observation":
                raise ValueError("measure accepts observation IDs only")
            row["images"] = {
                k: np.array(Image.open(self._root / p).convert("RGB"))
                for k, p in row["images"].items()
            }
            rows.append(row)
        epoch = self._epoch
        try:
            source = inspect.getsource(program)
        except (OSError, TypeError):
            source = dis.Bytecode(program).dis()
        try:
            value = self._readonly_call(program, rows)
            if self._epoch != epoch:
                raise ValueError("measurement programs must not move the robot")
        except Exception as exc:
            self._event(
                "measurement_error",
                {"label": str(label), "error": str(exc), "observations": list(observations)},
            )
            raise
        key = f"m{len(self._records):05d}"
        self._records[key] = dict(
            kind="measurement",
            label=str(label),
            epoch=max(r["epoch"] for r in rows),
            observations=list(observations),
            value=value,
            program=source,
            program_sha256=hashlib.sha256(source.encode()).hexdigest(),
            observation_input_used_syntactically=bool(
                getattr(program, "__code__", None) and program.__code__.co_argcount
                and any(i.opname == "LOAD_FAST" and i.argval == program.__code__.co_varnames[0]
                        for i in dis.get_instructions(program))
            ),
        )
        self._event("measure", {"id": key})
        return key

    def track(self, observations, points_rc, camera="cam_head", label="point tracks"):
        """Track captured RGB; stores a measurement with exact observation IDs/steps."""
        steps = [self.read(key)["step"] for key in observations]
        if len(steps) < 2 or any(b <= a for a, b in zip(steps, steps[1:], strict=False)):
            raise ValueError("tracking requires increasing captured steps from one episode")

        def program(rows):
            value = self._robot.perception.track([row["images"][camera] for row in rows], points_rc)
            return {**value, "camera": camera, "steps": steps}

        return self.measure(label, program, observations)

    def analyze_motion(self, tracking_record, object_indices, reference_indices, min_points=3):
        """Store relative motion derived from a recorded track, retaining its evidence epoch."""
        self._assert_writable()
        record = self.read(tracking_record)
        if record["kind"] != "measurement" or "tracks_rc" not in record["value"]:
            raise ValueError("requires a tracking measurement ID")
        value = self._robot.perception.relative_motion(
            record["value"], object_indices, reference_indices, min_points
        )
        key = f"m{len(self._records):05d}"
        self._records[key] = dict(
            kind="measurement",
            label="relative motion",
            epoch=record["epoch"],
            observations=record["observations"],
            value=value,
            source_measurements=[tracking_record],
            parameters=dict(
                object_indices=list(object_indices),
                reference_indices=list(reference_indices),
                min_points=min_points,
            ),
            program="perception.relative_motion/v1",
        )
        self._event("relative_motion", {"id": key, "source": tracking_record})
        return key

    def read(self, record):
        """Read a copy of recorded evidence; observation image paths are relative to physical/."""
        return copy.deepcopy(self._records[record])

    def claim(self, name, status, evidence, scope):
        """Legacy notes may only be unknown; register and execute a relation for support."""
        self._assert_writable()
        if status != "unknown" or name in self._relations:
            raise ValueError("use define_relation/execute for measured relation evidence")
        if not scope:
            raise ValueError("scope required")
        for key in evidence:
            self.read(key)
        self._claims[str(name)] = dict(
            status="unknown",
            evidence=list(evidence),
            scope=str(scope),
            epoch=self._epoch,
            origin="agent_note",
        )
        self._event("note", {"name": str(name)})
        return copy.deepcopy(self._claims[str(name)])

    def fit_effect(self, name, measurements, scope):
        """Fit a local affine effect model from measurements with action/effect arrays.

        Samples are agent-produced, not ground truth. Requires full-rank design;
        training RMSE is not validation. Scope is declared, not automatically verified.
        """
        import numpy as np

        self._assert_writable()
        if not scope or not measurements:
            raise ValueError("provide samples and a physical applicability scope")
        rows = [self._records[k] for k in measurements]
        if any(r["kind"] != "measurement" for r in rows):
            raise ValueError("models require measurement IDs")
        x = np.asarray([r["value"]["action"] for r in rows], dtype=float)
        y = np.asarray([r["value"]["effect"] for r in rows], dtype=float)
        if x.ndim != 2 or y.ndim != 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("action/effect must be finite vectors")
        design = np.column_stack([x, np.ones(len(x))])
        if np.linalg.matrix_rank(design) != design.shape[1]:
            raise ValueError("insufficient independent samples for affine calibration")
        weights = np.linalg.lstsq(design, y, rcond=None)[0]
        model = dict(
            weights=weights.tolist(),
            scope=str(scope),
            evidence=list(measurements),
            train_rmse=float(np.sqrt(np.mean((design @ weights - y) ** 2))),
            action_min=x.min(axis=0).tolist(),
            action_max=x.max(axis=0).tolist(),
            valid=True,
        )
        self._invalidate([f"model:{name}"], "model refitted")
        self._models[str(name)] = model
        self._event("fit_effect", {"name": str(name), **model})
        return copy.deepcopy(model)

    def predict(self, name, action):
        """Predict within the declared local model; reports bounding-box extrapolation."""
        import numpy as np

        model = self._models[name]
        if not model["valid"]:
            raise ValueError("model invalidated; recalibrate first")
        x = np.asarray(action, dtype=float)
        if x.shape != (len(model["weights"]) - 1,) or not np.isfinite(x).all():
            raise ValueError("invalid action shape or non-finite input")
        return dict(
            effect=(np.r_[x, 1] @ np.asarray(model["weights"])).tolist(),
            extrapolation=bool(np.any(x < model["action_min"]) or np.any(x > model["action_max"])),
            scope=model["scope"],
        )

    def invalidate_model(self, name, reason):
        """Invalidate after contact/grasp conditions change or predictions disagree."""
        self._assert_writable()
        self._invalidate([f"model:{name}"], str(reason))
        self._event("invalidate_model", {"name": name, "reason": str(reason)})

    def status(self):
        """Compact current beliefs; a supported claim is still only an agent interpretation."""
        return copy.deepcopy(
            dict(
                epoch=self._epoch,
                claims=self._claims,
                consumers=self._consumers,
                objects=self._objects,
                derived={
                    k: {
                        "valid": v["valid"],
                        "version": v["version"],
                        "reason": v.get("reason"),
                        "dependencies": v["dependencies"],
                    }
                    for k, v in self._derived.items()
                },
                latest_command=next(
                    (
                        dict(id=k, **v)
                        for k, v in reversed(self._records.items())
                        if v["kind"] == "command"
                    ),
                    None,
                ),
                program_versions={k: v[-1]["version"] for k, v in self._programs.items()},
                latest_operation=next(reversed(self._operations), None),
                models={
                    k: {
                        "scope": v["scope"],
                        "valid": v["valid"],
                        "reason": v.get("invalidation_reason"),
                    }
                    for k, v in self._models.items()
                },
            )
        )

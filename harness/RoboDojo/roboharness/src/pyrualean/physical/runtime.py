"""Versioned measurements, dependency invalidation and recorded physical operations."""

from __future__ import annotations

import copy
import dis
import hashlib
import inspect
import json


class PhysicalExecution:
    def _init_execution(self):
        self._programs = {}
        self._functions = {}
        self._relations = {}
        self._operations = {}
        self._active_operation = None
        self._readonly_depth = 0

    def _assert_writable(self):
        if self._readonly_depth:
            raise RuntimeError("measurement/check callbacks cannot mutate the physical workspace")

    def _readonly_call(self, function, *args):
        self._readonly_depth += 1
        try:
            return json.loads(json.dumps(function(*args), allow_nan=False))
        finally:
            self._readonly_depth -= 1

    def _require_dependencies(self, dependencies):
        for dep in dependencies:
            kind, name = dep.split(":", 1)
            table = {
                "program": self._programs,
                "relation": self._relations,
                "model": self._models,
                "object": self._objects,
                "derived": self._derived,
                "robot": {"state": True},
            }.get(kind)
            if table is None or name not in table:
                raise ValueError(f"unknown dependency: {dep}")

    def _invalidate(self, dependencies, reason):
        pending = set(dependencies)
        visited = set()
        while pending:
            dep = pending.pop()
            if dep in visited:
                continue
            visited.add(dep)
            for name, ref in self._objects.items():
                if dep == f"object:{name}":
                    ref.update(status="stale", reason=reason)
            for name, result in self._derived.items():
                if dep == f"derived:{name}" or dep in result["dependencies"]:
                    result.update(valid=False, reason=reason)
                    pending.add(f"derived:{name}")
            for name, relation in self._relations.items():
                object_changed = (
                    dep.startswith("object:") and dep.split(":", 1)[1] in relation["objects"]
                )
                if dep == f"relation:{name}" or dep in relation["dependencies"] or object_changed:
                    if name in self._claims:
                        self._claims[name].update(status="stale", stale_reason=reason)
                    pending.add(f"relation:{name}")
            for name, model in self._models.items():
                if dep == f"model:{name}" or dep in model.get("dependencies", []):
                    model.update(valid=False, invalidation_reason=reason)
                    pending.add(f"model:{name}")

    def define_measurement(self, name, program):
        """Register program(rows)->finite JSON; re-registration creates a new version.

        rows contain captured RGB/state. Prefer {'valid': bool, 'value': [...]}.
        Replacing a program invalidates its dependent relations and effect models.
        """
        self._assert_writable()
        if self._active_operation is not None:
            raise RuntimeError("cannot revise programs during an operation")
        if not isinstance(name, str) or not name or not callable(program):
            raise ValueError("measurement needs a name and callable")
        try:
            source = inspect.getsource(program)
        except (TypeError, OSError):
            source = dis.Bytecode(program).dis()
        history = self._programs.setdefault(name, [])
        entry = dict(
            version=len(history) + 1,
            source=source,
            sha256=hashlib.sha256(source.encode()).hexdigest(),
        )
        history.append(entry)
        self._functions[name] = program
        self._invalidate([f"program:{name}"], "measurement program revised")
        self._event("define_measurement", {"name": name, **entry})
        return entry["version"]

    def define_relation(self, name, program, measurements, scope, objects=None, requires=None):
        """Register check(before_values, after_values)->{'status': ..., 'reason': ...}.

        Values are keyed by measurement name; status is supported/contradicted/unknown.
        Dependencies are measurement programs and optional existing relations. Object
        names are agent declarations used for selective invalidation, not detected truth.
        """
        self._assert_writable()
        if self._active_operation is not None:
            raise RuntimeError("cannot revise relations during an operation")
        if not name or not callable(program) or not measurements or not scope:
            raise ValueError("relation requires name, check, measurements and scope")
        deps = [f"program:{m}" for m in measurements]
        deps += [f"relation:{r}" for r in (requires or [])]
        if f"relation:{name}" in deps:
            raise ValueError("cyclic relation dependency")
        self._require_dependencies(deps)
        # Detect cycles when replacing an existing relation too.
        pending, seen = list(requires or []), set()
        while pending:
            item = pending.pop()
            if item == name:
                raise ValueError("cyclic relation dependency")
            if item not in seen:
                seen.add(item)
                pending.extend(
                    d.split(":", 1)[1]
                    for d in self._relations[item]["dependencies"]
                    if d.startswith("relation:")
                )
        key = f"check/{name}"
        self.define_measurement(key, program)
        deps.append(f"program:{key}")
        self._invalidate([f"relation:{name}"], "relation revised")
        self._relations[name] = dict(
            check=key,
            measurements=list(measurements),
            dependencies=deps,
            scope=str(scope),
            objects=list(objects or []),
        )
        self._claims[name] = dict(
            status="unknown",
            evidence=[],
            scope=str(scope),
            origin="registered_check",
            epoch=self._epoch,
        )
        self._event("define_relation", {"name": name, **self._relations[name]})

    def _run_measurement(self, name, observation):
        key = self.measure(name, self._functions[name], [observation])
        self._records[key].update(
            program_name=name, program_version=self._programs[name][-1]["version"]
        )
        self._save()
        return key

    def _check_relation(self, name, before, after, operation):
        relation = self._relations[name]
        evidence = list(before.values()) + list(after.values())
        before_values = {m: self.read(before[m])["value"] for m in relation["measurements"]}
        after_values = {m: self.read(after[m])["value"] for m in relation["measurements"]}
        values = list(before_values.values()) + list(after_values.values())
        prerequisites = [
            d.split(":", 1)[1] for d in relation["dependencies"] if d.startswith("relation:")
        ]
        if any(self._claims[r]["status"] != "supported" for r in prerequisites):
            value = dict(status="unknown", reason="relation dependency is not supported")
        elif any(not isinstance(v, dict) or v.get("valid") is not True for v in values):
            value = dict(status="unknown", reason="measurement validity not established")
        else:
            value = self._readonly_call(
                self._functions[relation["check"]], before_values, after_values
            )
        if (
            not isinstance(value, dict)
            or value.get("status") not in ("supported", "contradicted", "unknown")
            or not isinstance(value.get("reason"), str)
        ):
            raise ValueError("check must return status and a reason string")
        self._invalidate([f"relation:{name}"], "relation evidence updated")
        self._claims[name] = dict(
            **value,
            evidence=evidence,
            scope=relation["scope"],
            epoch=self._epoch,
            operation=operation,
            origin="executed_check",
            versions={
                m: self._programs[m][-1]["version"]
                for m in [*relation["measurements"], relation["check"]]
            },
        )
        self._event("check", {"name": name, **self._claims[name]})
        return copy.deepcopy(self._claims[name])

    def execute(
        self,
        label,
        action=None,
        parameters=None,
        measurements=None,
        checks=None,
        requires=None,
        affects=None,
        _diagnostic_plan=None,
        _check_anchor=None,
    ):
        """Bind observations, real command receipts and executable checks in one operation.

        action(parameters) runs existing robot APIs. None performs observation-only
        checks. Missing required supported relations block before any motion. affects
        is an optional non-empty list of object names; omit for conservative all-state
        invalidation. Agent declarations are not physical guarantees. Exceptions remain
        exceptions; partial execution and failed post-observation are saved in the record.
        """
        self._assert_writable()
        if self._active_operation is not None:
            raise RuntimeError("nested physical operations are not supported")
        if affects is not None and (
            not isinstance(affects, list)
            or not affects
            or any(not isinstance(x, str) or not x for x in affects)
        ):
            raise ValueError("affects must be a nonempty list or None")
        if action is not None and not callable(action):
            raise ValueError("action must be callable or None")
        parameters = json.loads(json.dumps(parameters or {}, allow_nan=False))
        requested_checks = list(dict.fromkeys(checks or []))
        for name in requested_checks:
            if name not in self._relations:
                raise ValueError(f"unknown relation check {name}")
        # Sort only requested checks. Other prerequisites retain their current
        # state; asking for one check must not silently trigger extra programs.
        checks = []
        visited = set()

        def schedule(name):
            if name in visited:
                return
            visited.add(name)
            for dep in self._relations[name]["dependencies"]:
                if dep.startswith("relation:") and dep.split(":", 1)[1] in requested_checks:
                    schedule(dep.split(":", 1)[1])
            checks.append(name)

        for name in requested_checks:
            schedule(name)
        names = list(
            dict.fromkeys(
                list(measurements or [])
                + [m for c in checks for m in self._relations[c]["measurements"]]
            )
        )
        for name in names:
            if name not in self._functions:
                raise ValueError(f"unknown measurement {name}")
        if _check_anchor is not None:
            if set(_check_anchor) != set(names):
                raise ValueError("check anchor must cover operation measurements")
            for name, key in _check_anchor.items():
                row = self.read(key)
                if row.get("program_name") != name or row.get("program_version") != self._programs[name][-1]["version"]:
                    raise ValueError("check anchor program changed")
        required = list(requires or [])
        self._require_dependencies([f"relation:{r}" for r in required])
        key = f"op{len(self._operations):05d}"
        record = dict(
            id=key,
            label=str(label),
            parameters=parameters,
            affects=affects,
            requires=required,
            execution="pending",
            before={},
            after={},
            checks={},
            motion_start_epoch=self._epoch,
            measurement_versions={m: self._programs[m][-1]["version"] for m in names},
        )
        if _check_anchor is not None:
            record["check_anchor"] = copy.deepcopy(_check_anchor)
        if _diagnostic_plan is not None:
            record["diagnostic_plan"] = copy.deepcopy(_diagnostic_plan)
        if action is not None:
            try:
                action_source = inspect.getsource(action)
            except (TypeError, OSError):
                action_source = dis.Bytecode(action).dis()
            record["action_program"] = action_source
            record["action_sha256"] = hashlib.sha256(action_source.encode()).hexdigest()
        self._operations[key] = record
        blocked = [r for r in required if self._claims[r]["status"] != "supported"]
        if blocked:
            record.update(execution="blocked", blocked_by=blocked)
            self._event("operation", record)
            return copy.deepcopy(record)
        ledger = getattr(self._robot, "_ledger", None)
        start = len(ledger.records) if ledger is not None else 0
        self._active_operation = key
        primary = None
        try:
            before = self.capture(f"{label}:before")
            record["before_observation"] = before
            record["before"] = {m: self._run_measurement(m, before) for m in names}
            record["execution"] = "running"
            self._event("operation_started", record)
            if action is not None:
                action(copy.deepcopy(parameters))
            record["execution"] = "completed"
        except BaseException as exc:
            primary = exc
            record.update(execution="error", error=f"{type(exc).__name__}: {exc}")
        finally:
            try:
                after = self.capture(f"{label}:after")
                record["after_observation"] = after
                record["after"] = {m: self._run_measurement(m, after) for m in names}
                # Requested checks run after their requested prerequisites.
                if record["execution"] == "completed":
                    for c in checks:
                        record["checks"][c] = self._check_relation(
                            c, _check_anchor if _check_anchor is not None else record["before"], record["after"], key
                        )
            except BaseException as exc:
                record["verification_error"] = f"{type(exc).__name__}: {exc}"
                if primary is None:
                    primary = exc
            finally:
                if primary is not None:
                    self._invalidate([f"relation:{c}" for c in checks], "operation incomplete")
                record["motion_end_epoch"] = self._epoch
                record["commands"] = (
                    [r.to_dict() for r in ledger.records[start:] if r.stateful]
                    if ledger is not None
                    else []
                )
                self._active_operation = None
                self._event("operation", record)
        if primary is not None:
            raise primary
        return copy.deepcopy(record)

    def operation(self, name):
        """Return an immutable copy of an operation's measurements and actual receipts."""
        return copy.deepcopy(self._operations[name])

    def fit_operations(self, name, operations, measurement, action_key, scope, requires=None):
        """Fit vector after-minus-before effects from completed operations.

        measurement must return {'valid': True, 'value': [numbers]}; action_key is
        the numeric vector passed to action(parameters), NOT actual joint motion.
        Raw native command receipts remain attached for auditing partial execution.
        Dependencies invalidate models when source programs/required relations change.
        """
        import numpy as np

        self._assert_writable()
        deps = [f"program:{measurement}"] + [f"relation:{r}" for r in (requires or [])]
        self._require_dependencies(deps)
        if any(self._claims[r]["status"] != "supported" for r in (requires or [])):
            raise ValueError("model dependencies must be supported")
        samples = []
        for op in operations:
            row = self._operations[op]
            if row["execution"] != "completed" or row.get("verification_error"):
                raise ValueError("calibration requires complete, verified operation records")
            if any(not c["ok"] for c in row["commands"]):
                raise ValueError("calibration includes a failed native command")
            if row["motion_end_epoch"] == row["motion_start_epoch"]:
                raise ValueError("calibration requires executed motion")
            if (
                row["measurement_versions"][measurement]
                != self._programs[measurement][-1]["version"]
            ):
                raise ValueError("calibration measurement version is stale")
            before = self.read(row["before"][measurement])["value"]
            after = self.read(row["after"][measurement])["value"]
            if before.get("valid") is not True or after.get("valid") is not True:
                raise ValueError("calibration measurements must explicitly be valid")
            value = dict(
                action=row["parameters"][action_key],
                effect=(np.asarray(after["value"]) - np.asarray(before["value"])).tolist(),
            )
            key = f"m{len(self._records):05d}"
            self._records[key] = dict(
                kind="measurement",
                epoch=self._epoch,
                value=value,
                operation=op,
                derived_from=[row["before"][measurement], row["after"][measurement]],
            )
            samples.append(key)
        result = self.fit_effect(name, samples, scope)
        self._models[name].update(dependencies=deps, operations=list(operations))
        self._event("fit_operations", {"name": name, "dependencies": deps})
        return {**result, "dependencies": deps, "operations": list(operations)}


class PhysicalRuntime:
    """Public execution entrypoint; shares the single physical workspace.

    PhysicalExecution implements the storage-aware execution engine above. This
    facade separates policy usage without duplicating state or success judgments.
    """

    def __init__(self, workspace):
        self._workspace = workspace

    def effect_block(self, label, probe, *, effect, on_supported,
                     on_contradicted, consumer, requires=None, affects=None):
        """Bind a bounded probe's before/after evidence to its next action.

        effect={check: registered_relation, expected: agent_explanation} is required.
        Only supported/contradicted dispatch the corresponding declared callback;
        unknown returns for measurement revision. Keep dependent release/transport
        out of probe: put it in on_supported. Free-space/observation calls need no block.
        consumer={'id': stable_plan_id, 'relations': [...]} binds continuation
        obligations; later consumer=stable_plan_id inherits them. They are freshly
        checked on the probe captures and cannot silently shrink. requires remains
        the probe's precondition. Explicit replacements retire an old plan with a reason.
        """
        from .effect_block import effect_block

        return effect_block(self._workspace, label, probe, effect=effect,
                            on_supported=on_supported, on_contradicted=on_contradicted,
                            consumer=consumer, requires=requires, affects=affects)

    def decide_and_execute(self, label, candidates, decision, branches, *, nominal_branch, affects=None):
        """Dispatch one local program under observation-bound alternative decisions.

        candidates reference executor.measure results with scope/rationale. Decision
        is read-only; branch callbacks take no arguments and may execute motion.
        Disagreement returns each candidate's branch for Agent revision.
        """
        from .decision_contract import contract

        return contract(self._workspace, label, candidates, decision, branches,
                        nominal_branch=nominal_branch, affects=affects)

    def diagnose(
        self, label, measurement, branches, *, unit, action=None, parameters=None, affects=None
    ):
        """Test predeclared numeric alternatives and archive evidence; no automatic action.

        measurement(rows) uses before/after captures and returns valid, value,
        uncertainty, uncertainty_source. Branches have name, interval and next_action.
        Only a measurement interval wholly inside exactly one branch selects it.
        Ambiguous/invalid evidence remains unknown. Errors are archived and raised.
        """
        from .diagnostics import diagnose

        return diagnose(
            self._workspace,
            label,
            measurement,
            branches,
            unit=unit,
            action=action,
            parameters=parameters,
            affects=affects,
        )

    def execute(
        self,
        label,
        action=None,
        parameters=None,
        measurements=None,
        checks=None,
        requires=None,
        affects=None,
    ):
        """Check prerequisites, execute, measure and update workspace relations.

        action(args) calls the existing code-only robot primitives. None performs
        observation-only checks. Unmet requires block motion; errors still propagate.
        """
        return self._workspace.execute(
            label,
            action=action,
            parameters=parameters,
            measurements=measurements,
            checks=checks,
            requires=requires,
            affects=affects,
        )

    def inspect_requirements(self, requires):
        """Report missing evidence without moving or choosing a diagnostic action."""
        claims = self._workspace.status()["claims"]
        required = list(requires)
        states = {name: claims.get(name, {"status": "unregistered"}) for name in required}
        unresolved = [name for name, value in states.items() if value["status"] != "supported"]
        return {"ready": not unresolved, "unresolved": unresolved, "states": states}

    def execute_derived(self, name, action, *, label=None, checks=None, affects=None):
        """Execute a fresh workspace calculation; stale results raise before motion."""
        return self._workspace.execute_derived(
            name, action, label=label, checks=checks, affects=affects
        )

    def capture(self, label="observation"):
        """Capture current RGB/proprioception and archive it; returns observation ID."""
        return self._workspace.capture(label)

    def measure(self, label, program, observations):
        """Run a read-only measurement program on captures and archive its result."""
        return self._workspace.measure(label, program, observations)

    def define_measurement(self, name, program):
        """Register a measurement program, invalidating dependent states on revision."""
        return self._workspace.define_measurement(name, program)

    def define_relation(self, name, program, measurements, scope, objects=None, requires=None):
        """Register a relation check; execute(checks=[name]) updates its assessment."""
        return self._workspace.define_relation(
            name, program, measurements, scope, objects, requires
        )

    def compute(self, name, program, dependencies):
        """Execute and store a dependency-bound calculation; workspace.derived reads it."""
        return self._workspace.derive(name, program, dependencies)

    def track(self, observations, points_rc, camera="cam_head", label="point tracks"):
        """Run toolkit tracking on captured evidence and store the measurement ID."""
        return self._workspace.track(observations, points_rc, camera, label)

    def analyze_motion(self, tracking_record, object_indices, reference_indices, min_points=3):
        """Execute relative-motion analysis and archive its source-linked result."""
        return self._workspace.analyze_motion(
            tracking_record, object_indices, reference_indices, min_points
        )

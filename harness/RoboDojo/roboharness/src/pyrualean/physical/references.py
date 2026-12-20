"""Persistent measured references and dependency-bound calculations.

Inspired by K1's region IDs/reference alignment; RGB estimates remain estimates.
No task-specific policy, object identity oracle or implicit depth reconstruction.
"""

import copy
import dis
import hashlib
import inspect
from dataclasses import asdict


class PhysicalReferences:
    def locate_object(self, name, description, camera="cam_head", min_score=0.2):
        """Refresh an explicit identity hypothesis using existing RGB locate.

        Callers must verify the returned region still represents the intended object.
        A current reference is a measured estimate, not a supported grasp relation.
        """
        self._assert_writable()
        value = asdict(self._robot.perception.get_3d(description, camera, min_score))
        observation = self.capture(f"locate:{name}")
        key = f"m{len(self._records):05d}"
        self._records[key] = dict(
            kind="measurement",
            label=f"locate:{name}",
            epoch=self._epoch,
            observations=[observation],
            value=value,
            program="RGB locate",
        )
        self._event("locate_object", {"id": key})
        return self.bind_object(name, key, description)

    def bind_object(self, name, measurement, description):
        """Bind/refresh an identity label from a current measurement; no identity guarantee."""
        self._assert_writable()
        if not isinstance(name, str) or not name or not description:
            raise ValueError("object name and description required")
        row = self.read(measurement)
        if row["kind"] != "measurement" or row.get("state_epoch", row["epoch"]) != self._epoch:
            raise ValueError("object requires a current measurement")
        value = row["value"]
        valid = (
            isinstance(value, dict)
            and value.get("valid") is not False
            and value.get("found") is not False
            and (
                value.get("valid") is True
                or (value.get("found") is True and value.get("center_xyz") is not None)
            )
        )
        self._invalidate([f"object:{name}"], "object reference refreshed")
        prior = self._objects.get(name, {})
        self._objects[name] = dict(
            description=str(description),
            measurement=measurement,
            version=prior.get("version", 0) + 1,
            epoch=self._epoch,
            status="current" if valid else "unknown",
            identity_verified=False,
        )
        self._event("bind_object", {"name": name, **self._objects[name]})
        return self.object(name)

    def object(self, name):
        """Read a reference with freshness and its original measurement."""
        ref = copy.deepcopy(self._objects[name])
        ref["value"] = self.read(ref["measurement"])["value"]
        return ref

    def _dependency_value(self, dependency):
        kind, name = dependency.split(":", 1)
        if kind == "robot" and name == "state":
            return asdict(self._robot.state())
        if kind == "object":
            ref = self.object(name)
            if ref["status"] != "current":
                raise ValueError(f"stale or unknown object: {name}")
            return ref
        if kind == "relation":
            ref = self._claims[name]
            if ref["status"] != "supported":
                raise ValueError(f"unsupported relation: {name}")
            return copy.deepcopy(ref)
        if kind == "derived":
            return self.derived(name)
        raise ValueError(
            "calculations accept object:, relation:, derived:, robot:state dependencies"
        )

    def derive(self, name, program, dependencies):
        """Compute finite JSON from explicit current dependencies in a read-only callback.

        program(inputs) receives a dict keyed by dependency strings. Store only
        calculations whose assumptions are declared; arbitrary Python variables are
        not automatically tracked. Refreshing any source invalidates this result.
        """
        self._assert_writable()
        if self._active_operation is not None:
            raise RuntimeError("derive outside an active operation")
        if not name or not callable(program) or not dependencies:
            raise ValueError("name, program and dependencies required")
        deps = list(dict.fromkeys(dependencies))
        self._require_dependencies(deps)
        pending, seen = list(deps), set()
        while pending:
            dep = pending.pop()
            if dep == f"derived:{name}":
                raise ValueError("cyclic calculation dependency")
            if dep not in seen and dep.startswith("derived:"):
                seen.add(dep)
                pending.extend(self._derived[dep.split(":", 1)[1]]["dependencies"])
        inputs = {d: self._dependency_value(d) for d in deps}
        value = self._readonly_call(program, inputs)
        try:
            source = inspect.getsource(program)
        except (TypeError, OSError):
            source = dis.Bytecode(program).dis()
        self._invalidate([f"derived:{name}"], "calculation replaced")
        version = self._derived.get(name, {}).get("version", 0) + 1
        self._derived[name] = dict(
            value=value,
            dependencies=deps,
            inputs=inputs,
            valid=True,
            epoch=self._epoch,
            version=version,
            program=source,
            sha256=hashlib.sha256(source.encode()).hexdigest(),
        )
        self._event("derive", {"name": name})
        return self.derived(name)

    def derived(self, name):
        """Reject invalidated results; the value must be explicitly recomputed."""
        row = self._derived[name]
        if not row["valid"]:
            raise ValueError(f"derived calculation {name!r} is stale: {row.get('reason')}")
        return copy.deepcopy(row["value"])

    def execute_derived(self, name, action, *, label=None, checks=None, affects=None):
        """Execute using a currently valid calculation snapshot as action(parameters).

        Validity is checked before the operation. Motions invalidate relevant sources
        and derived targets; this action's local snapshot is not revalidated mid-call.
        """
        self._assert_writable()
        value = self.derived(name)
        if not isinstance(value, dict):
            raise ValueError("execute_derived requires a dict calculation")
        operation_id = f"op{len(self._operations):05d}"
        version = self._derived[name]["version"]
        try:
            result = self.execute(
                label or name, action=action, parameters=value, checks=checks, affects=affects
            )
        finally:
            if operation_id in self._operations:
                self._operations[operation_id]["derived_source"] = {
                    "name": name,
                    "version": version,
                }
                self._event(
                    "derived_execution", {"id": operation_id, "name": name, "version": version}
                )
        return copy.deepcopy(self._operations[result["id"]])

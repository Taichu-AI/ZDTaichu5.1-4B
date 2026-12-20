"""Trusted infrastructure checkpoint of Python state, never exposed to the model.

Rebind capability objects to the new environment. Never rerun policy Python to
restore a namespace: it could execute motions or stochastic perception again.
"""

import io
import pickle
import types
import cloudpickle


def bindings(kit):
    return {
        "robot": kit.action_api,
        "tools": kit._globals["tools"],
        "workspace": kit._globals["workspace"],
        "display": kit._globals["display"],
        "builtins": kit._globals["__builtins__"],
        "owner": kit,
        "store": kit.store,
        "raw_robot": kit.robo,
        "physical": kit.robo._physical,
    }


def dump(kit):
    refs = {id(value): key for key, value in bindings(kit).items()}

    class Writer(cloudpickle.CloudPickler):
        def persistent_id(self, obj):
            if id(obj) in refs:
                return ("capability", refs[id(obj)])
            return None

    buffer = io.BytesIO()
    Writer(buffer).dump(kit._globals)
    return buffer.getvalue()


def restore(kit, payload):
    refs = bindings(kit)

    class Reader(pickle.Unpickler):
        def persistent_load(self, pid):
            if (
                not isinstance(pid, tuple)
                or len(pid) != 2
                or pid[0] != "capability"
                or pid[1] not in refs
            ):
                raise pickle.UnpicklingError("unknown checkpoint capability")
            return refs[pid[1]]

    restored = Reader(io.BytesIO(payload)).load()
    # cloudpickle reconstructs function globals separately from an outer dict.
    # Reuse that shared dictionary as the cell namespace, otherwise x=8 in a new
    # cell leaves def value(): return x reading the old x=1 silently.
    globals_maps, seen = {}, set()

    def visit(value):
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, types.FunctionType) and value.__module__ == "__policy__":
            globals_maps[id(value.__globals__)] = value.__globals__
            for cell in value.__closure__ or ():
                try:
                    visit(cell.cell_contents)
                except ValueError:
                    pass
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                visit(item)
        elif isinstance(value, type) and value.__module__ == "__policy__":
            for item in vars(value).values():
                visit(
                    item.__func__
                    if isinstance(item, (classmethod, staticmethod))
                    else item
                )

    for key, value in restored.items():
        if key not in ("__builtins__", "robot", "tools", "workspace", "display"):
            visit(value)
    if len(globals_maps) > 1:
        raise ValueError(
            "multiple independent dynamic namespaces cannot be restored safely"
        )
    kit._globals = next(iter(globals_maps.values()), restored)
    kit._globals.update(restored)
    if kit._globals.get("robot") is not kit.action_api:
        raise ValueError("namespace robot was not rebound")

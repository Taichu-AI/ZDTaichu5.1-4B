"""Implementation text for explicitly public APIs and episode-local programs."""
import ast
import inspect
import re
import textwrap


def _definition(name, function):
    signature = inspect.signature(function)
    signature = signature.replace(parameters=[p for p in signature.parameters.values()
                                               if p.name != 'self'])
    return dict(name=name, signature=str(signature),
                description=inspect.getdoc(function) or '',
                source=textwrap.dedent(inspect.getsource(function)))


def _helpers(name):
    # Fixed code definitions only: no attribute traversal into a live robot,
    # backend instance, model configuration, simulator or filesystem namespace.
    from .. import depth
    from ..perception import PerceptionTools
    from ...hosts import robodojo_sight
    mapping = {
        'tools.get_3d_depth': [PerceptionTools.get_3d_da, depth.query_surface, depth.surface_point],
        'tools.back_project_depth': [PerceptionTools.back_project_da, depth.query_pixel, depth.surface_point],
        'tools.estimate_depth': [depth.query_depth],
        'tools.estimate_size': [robodojo_sight.measure],
        'tools.get_3d_multiview': [robodojo_sight.measure],
        'tools.back_project_multiview': [robodojo_sight.measure],
    }
    return [_definition(fn.__name__, fn) for fn in mapping.get(name, [])]


def implementation(owner, namespaces, name, include_helpers=True):
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]*)?', name):
        raise ValueError('use a public name such as tools.get_3d_depth, robot.move_to or a saved program_id')
    if any(part.startswith('_') for part in name.split('.')):
        raise ValueError('private implementation paths are not public function names')
    if not isinstance(include_helpers, bool):
        raise ValueError('include_helpers must be a boolean')

    prefix, separator, local = name.partition('.')
    programs = owner.store.data['programs']
    program_name = local if separator and prefix == 'programs' else name if not separator else None
    if program_name is not None:
        key = program_name if program_name in programs else None
        if key is None:
            matches = [k for k, row in programs.items() if row['name'] == program_name]
            if len(matches) > 1:
                raise ValueError('multiple versions; specify a program_id: ' + ', '.join(matches))
            key = matches[0] if matches else None
        if key is not None:
            row = programs[key]
            tree = ast.parse(row['code'])
            fn = next(node for node in tree.body
                      if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == row['name'])
            return dict(name=row['name'], program_id=key, kind='saved_program',
                        signature='(' + ast.unparse(fn.args) + ')',
                        description=row.get('description') or ast.get_docstring(fn) or '',
                        preconditions=row['preconditions'], source=row['code'], helpers=[])
        if separator:
            raise ValueError('unknown saved program: ' + program_name)

    if not separator:
        prefix, local = 'tools', name
    if prefix not in namespaces:
        raise ValueError('choose tools, robot, workspace or programs; arbitrary module/file access is not supported')
    if prefix == 'tools':
        # Keep role-specific API availability identical to catalog().
        if local not in owner._globals['tools'].catalog():
            raise ValueError('unknown or unavailable public tool: ' + local)
    if prefix == 'robot' and local == 'checkpoint' and not getattr(owner, '_debug_branch', False):
        raise ValueError('checkpoint is only available inside independent debugging trials')
    method = next((getattr(cls, local, None) for cls in namespaces[prefix]
                   if callable(getattr(cls, local, None))), None)
    if method is None or local.startswith('_'):
        raise ValueError('unknown public function: ' + name)
    full_name = prefix + '.' + local
    result = _definition(full_name, method)
    result.update(kind='predefined', helpers=_helpers(full_name) if include_helpers else [])
    return result

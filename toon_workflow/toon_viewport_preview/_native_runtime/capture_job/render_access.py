"""Private paired probe of evaluated mesh access and per-mesh capture costs."""

from inspect import getsource
from textwrap import dedent
from time import perf_counter
from unittest.mock import patch


def install(pencil, stack, metrics, mode):
    if mode not in ('copied', 'evaluated', 'verified'):
        raise ValueError('Unknown isolated RENDER capture experiment')
    authority = None
    if mode == 'verified':
        from uuid import uuid4
        from ..capture_job.verified_access.guard import Authority
        authority = Authority(metrics, uuid4().hex)
        stack.callback(authority.clear)
    geometry = pencil('geometry')
    body = dedent(getsource(geometry.Mesh.__init__))

    def replace(old, new):
        nonlocal body
        if body.count(old) != 1:
            raise ValueError('Frozen capture anchor changed: ' + old)
        body = body.replace(old, new)

    def cost(label, started):
        now = perf_counter()
        key = 'capture_' + label + '_seconds'
        metrics[key] = metrics.get(key, 0.) + now - started
        return now

    # Both A and B use the same clocks and keep all evaluated material/UV fields.
    # B is intentionally opt-in until real RENDER witnesses prove equivalence.
    replace('    evaluated = obj.evaluated_get(graph)',
            '    tick = _access_clock()\n    evaluated = obj.evaluated_get(graph)')
    acquire = 'evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=graph)'
    replace('    mesh = ' + acquire,
            '    borrowed = _access_borrow() and graph.mode == "RENDER" and evaluated.is_evaluated and evaluated.type == "MESH"\n'
            '    mesh = evaluated.data if borrowed else ' + acquire + '\n'
            '    tick = _access_cost("acquire", tick)')
    for anchor, label in (
        ('local = _array(mesh.vertices', 'tessellate'),
        ('normals = _array(mesh.polygons', 'positions_indices'),
        ('loop_edges = _scalar_array', 'normals_centers'),
        ('cached = connectivity_cache.get', 'corner_indices'),
        ('real_edge_count = self.original_edge_count', 'connectivity'),
        ('self.layers=[]', 'selectors_materials'),
        ('sharp=_scalar_array', 'color_uv'),
        ('points = self.vertices[self.triangles]', 'smoothing'),
    ):
        replace('        ' + anchor, '        tick = _access_cost("' + label + '", tick)\n        ' + anchor)
    replace('        evaluated.to_mesh_clear()',
            '        tick = _access_cost("triangle_fields", tick)\n'
            '        if not borrowed:\n            evaluated.to_mesh_clear()\n'
            '        tick = _access_cost("release", tick)')
    body += '\n    _access_cost("cache_put", tick)\n'
    namespace = dict(vars(geometry), _access_clock=perf_counter, _access_cost=cost,
                     _access_borrow=authority.borrow.get if authority is not None else lambda: mode == 'evaluated')
    exec(compile(body, '<signed RENDER capture access trial>', 'exec'), namespace)
    constructor = namespace['__init__']
    if authority is not None:
        constructor = authority.wrap(constructor)
    stack.enter_context(patch.object(geometry.Mesh, '__init__', constructor))

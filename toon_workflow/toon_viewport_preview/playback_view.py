# SPDX-License-Identifier: GPL-3.0-or-later
"""Detached authored inputs for drawing a cached viewport pose."""
from types import SimpleNamespace

import numpy as np

from . import playback_cache


def scene_for_display(scene):
    session = playback_cache.owner(scene)
    return session.source if session is not None and scene == session.preview else scene


def capture(context, number, remaining):
    from . import addon, output_scope
    scene = context.scene
    graph = context.evaluated_depsgraph_get()
    settings = getattr(scene, addon.PROP)
    plan = addon.effective_preset(scene) if settings.style_mode == 'PRESET' else None
    fields = ('line_width', 'opacity', 'silhouette', 'open_edges', 'marked_edges', 'material_edges',
              'wireframe_edges', 'crease_edges', 'crease_angle', 'visibility', 'style_mode',
              'width_multiplier', 'intersection_enabled', 'basic_line_set_id', 'basic_elements_only')
    style = SimpleNamespace(**{name: getattr(settings, name) for name in fields},
                            line_color=tuple(settings.line_color),
                            groups=tuple(SimpleNamespace(**{key: getattr(group,key) for key in (
                                'name','enabled','width_scale','opacity','line_set_id','elements_only')})
                                         for group in settings.groups))
    points = {obj.name: np.array(obj.evaluated_get(graph).matrix_world.translation, np.float64)
              for obj in context.view_layer.objects}
    boil = addon._line_boil_snapshot(context, graph)
    result = dict(settings=style, signature=addon._style_signature(settings), plan=plan,
                  amounts=addon._map_amounts(scene, plan) if plan else {},
                  dashes=addon._dash_patterns(scene, plan) if plan else {},
                  chain=addon._chain_inputs(scene,plan) if plan else None, points=points,
                  background=output_scope.background(scene, context.view_layer.name))
    # The common unanimated plan already belongs to addon's scene cache. An
    # animated authored plan is a separate document and is charged to this frame.
    extra = 0
    if boil is not None:
        result['line_boil'] = boil
        extra += 4 * len(addon._line_boil_key(boil).encode('utf8'))
    if plan is not None and plan is not addon._preset(scene):
        import json
        extra += 4 * len(json.dumps(plan['raw'], ensure_ascii=False).encode('utf8'))
    return result, extra + sum(v.nbytes + len(name.encode('utf8')) + 128 for name,v in points.items())

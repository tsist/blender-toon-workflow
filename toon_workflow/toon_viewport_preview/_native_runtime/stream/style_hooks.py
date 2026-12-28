# SPDX-License-Identifier: GPL-3.0-or-later
"""One solid-author route crosses the DLL boundary once before Object cuts."""

import ctypes as ct
from time import perf_counter
from unittest.mock import patch

import numpy as np


_I64 = ct.c_int64
_PTR = ct.c_void_p
_F64 = ct.c_double
_DEFAULT_ERRORS = dict(divide='warn', over='warn', under='ignore', invalid='warn')


def _offscreen_parents(segments, clip, projection, width, height, padding):
    """Convex homogeneous half-spaces with a transform roundoff guard."""
    outside = np.zeros(len(segments), dtype=bool)
    if not (0 <= padding <= 65536 and width > 0 and height > 0):
        return outside
    m = np.asarray(projection, np.float64)
    rows = np.flatnonzero((clip[:,:,3] <= 0.).any(axis=1))
    if not len(rows):
        return outside
    extent = np.max(np.abs(segments[rows]), axis=1)
    if not np.isfinite(extent).all() or extent.max(initial=0.) > 1.e50:
        return outside
    bound = extent @ np.abs(m[:, :3]).T + np.abs(m[:, 3])
    w = clip[rows, :, 3]
    # The scalar fallback interpolates non-positive w in world space.
    # Points outside the same plane remain outside under this interpolation.
    for axis, k in enumerate((1.+2.*padding/width, 1.+2.*padding/height, 1.)):
        tol = 1024 * np.finfo(float).eps * (1. + k * bound[:,3] + bound[:,axis])
        for sign in (-1., 1.):
            outside[rows] |= (k*w+sign*clip[rows,:,axis] < -tol[:,None]).all(axis=1)
    return outside


class _Input(ct.Structure):
    _fields_ = [(name, _PTR) for name in ('world', 'clip', 'phase', 'width_map', 'alpha_map', 'edge_extent',
                'clip_extent', 'projection', 'knots', 'width_positions', 'widths', 'alpha_positions', 'alphas')]
    _fields_ += [(name, _I64) for name in ('count', 'knot_count', 'width_count', 'alpha_count', 'midpoint')]
    _fields_ += [(name, _F64) for name in ('width_scale', 'alpha_scale', 'canvas_width', 'canvas_height', 'padding')]


class _Output(ct.Structure):
    _fields_ = [(name, _PTR) for name in ('projected', 'world', 'widths', 'alphas', 'parent', 'source_xy', 'source_weights')]
    _fields_ += [(name, _I64) for name in ('capacity', 'selected', 'emitted', 'retained', 'legacy_submissions')]


def _bind_legacy(module, dll):
    """Route and Object cuts retain the older ABI in the same library."""
    if dll.routed_abi() != 1:
        raise RuntimeError('Unexpected routed style ABI')
    definitions = {
        'route_groups': (None, [_I64]*3+[_PTR]*9),
        'prepare_solid': (_I64, [_I64]+[_PTR]*4+[_F64]*3+[_PTR]*3),
        'emit_solid': (_I64, [_I64]+[_PTR]*7+[_I64]+[_PTR]*2+[_I64]+[_PTR]*2+[_I64]+[_F64]*2
                       + [ct.c_bool, _I64, module.Emit]),
        'clip_solid': (_I64, [_I64]+[_PTR]*4+[_F64]*3+[module.Clip]),
        'cut_ordered': (_I64, [_I64]+[_PTR]*7+[_I64, module.Cut]),
    }
    for name, (returns, arguments) in definitions.items():
        export = getattr(dll, name)
        export.argtypes = arguments
        export.restype = returns


def _addresses(*arrays):
    return (array.ctypes.data for array in arrays)


def install(pencil, dll, stack, metrics, *, layer_stream=False, cancel_address=None, native_parent_inputs=False):
    if type(native_parent_inputs) is not bool:
        raise TypeError('Native parent inputs requires a boolean')
    routed = pencil('native_routed')
    strokes = pencil('strokes')
    baseline = strokes._styled_segments_steps
    layer_job = None
    if layer_stream:
        from .layer_job import install as install_layer
        layer_job = install_layer(pencil,dll,stack,metrics,_Input,cancel_address)
    parent_inputs_supported = False
    if native_parent_inputs and layer_job is not None:
        capability = getattr(dll, 'toon_layer_stream_parent_inputs_abi', None)
        if capability is not None:
            capability.argtypes = []
            capability.restype = ct.c_uint32
            parent_inputs_supported = capability() == 1
    _bind_legacy(routed, dll)
    stream = dll.toon_style_stream
    stream.argtypes = [ct.POINTER(_Input), ct.POINTER(_Output)]
    stream.restype = ct.c_int
    dll.toon_style_stream_abi.argtypes = []
    dll.toon_style_stream_abi.restype = ct.c_uint32
    if dll.toon_style_stream_abi() != 1:
        raise RuntimeError('Unexpected author stream ABI')
    metrics.update(style_stream_routes=0, style_stream_parents=0, style_stream_old_blocks=0,
                   style_stream_old_ctypes_submissions=0, style_stream_seconds=0.,
                   style_stream_emitted=0, style_stream_retained=0,
                   style_stream_native_parent_inputs_enabled=parent_inputs_supported,
                   style_stream_native_parent_routes=0, style_stream_native_parent_count=0)

    class Native(routed.Native):
        def solid_route(self, segments, parameters, width_map, alpha_map, brush, width_px, alpha_scale,
                        supports, projection, width, height, provenance, parent_clip):
            count = len(segments)
            if type(brush) is not dict or count > 131_072:
                return None, 'mode'
            padding = brush.get('_projection_padding', 0.)
            if (any(type(x) not in (int, float) for x in (padding, width_px, alpha_scale, width, height))
                    or not 0 <= padding <= 65536 or not 0 < width < 1e9 or not 0 < height < 1e9
                    or not np.isfinite([alpha_scale, width_px]).all() or abs(width_px) > 1e9):
                return None, 'mode'
            registry = brush.get('_source_alpha_curves')
            if registry is None or type(alpha_scale) is not float or not 0. <= alpha_scale <= 1.:
                return None, 'source-alpha-registry'
            for key, column, shape, bound in (
                    ('segments', segments, (count, 2, 3), 1e50), ('phase', parameters, (count, 2), 1.),
                    ('width-map', width_map, (count, 2), 1e6), ('alpha-map', alpha_map, (count, 2), 1.)):
                if type(column) is not np.ndarray or column.dtype != np.float64 or column.shape != shape:
                    return None, key
                if not parent_inputs_supported and (not np.isfinite(column).all() or np.max(abs(column), initial=0.) > bound):
                    return None, key
            if not isinstance(supports, np.ndarray) or supports.shape != (count, 2):
                return None, 'range'
            if not parent_inputs_supported and (np.any(parameters < 0.) or np.any(alpha_map < 0.)):
                return None, 'range'
            curves = self.prepared_curves(brush)
            if curves is None:
                return None, 'curves'
            knots, wpos, wcurve, apos, acurve = curves
            code = registry.code(brush['alpha_curve'], strokes.source_alpha._PLAIN_CURVE_SCALARS)
            if code is None:
                return None, 'source-alpha-curves'
            projection = np.ascontiguousarray(projection, np.float64)
            if projection.shape != (4, 4) or not np.isfinite(projection).all():
                return None, 'projection'
            clip = parent_clip
            if clip is None:
                if parent_inputs_supported:
                    with np.errstate(over='ignore', invalid='ignore'):
                        clip = routed.canvas_projection(segments, projection)
                else:
                    clip = routed.canvas_projection(segments, projection)
            if type(clip) is not np.ndarray or clip.shape != (count, 2, 4) or clip.dtype != np.float64:
                return None, 'parent-projection'
            if not parent_inputs_supported and (not np.isfinite(clip).all() or not np.all(clip[:, :, 3] > 0.)):
                return None, 'parent-projection'
            midpoint = bool((len(wcurve) and brush['width_map'] is not None)
                            or (len(acurve) and brush['alpha_map'] is not None))
            parents, tail = divmod(count, 128)
            per_parent = (2 if midpoint else 1) * max(len(knots)-1, 1)
            capacity = parents*min(65536, per_parent*128) + min(65536, per_parent*tail)
            if capacity > 262_144 and layer_job is None:
                return None, 'route-budget'
            columns = (segments, clip, parameters, width_map, alpha_map)
            settings = (projection, knots, wpos, wcurve, apos, acurve)
            if parent_inputs_supported:
                packed = tuple(np.require(array, requirements=('C', 'A')) for array in (*columns, *settings))
                addresses = (*_addresses(*packed[:5]), None, None, *_addresses(*packed[5:]))
            else:
                edge_extent = np.max(abs(segments), axis=1)
                clip_extent = edge_extent @ abs(projection[:, :3]).T + abs(projection[:, 3])
                packed = tuple(np.ascontiguousarray(array) for array in (*columns, edge_extent, clip_extent, *settings))
                addresses = tuple(_addresses(*packed))
            args = _Input(*addresses, count, len(knots), len(wcurve), len(acurve), midpoint,
                          width_px, alpha_scale, width, height, padding)
            if layer_job is not None:
                result = layer_job(args,None,None,brush.get('_native_cut_context'),provenance)
                if result is None:
                    return None,'native-layer'
                if parent_inputs_supported:
                    metrics['style_stream_native_parent_routes'] += 1
                    metrics['style_stream_native_parent_count'] += count
                fragments, measured = result
                parents = fragments.pop('parents')
                source_xy = fragments.pop('source_xy')
                weights = fragments.pop('source_weights')
                si=pencil('stream_index')
                extra={name:value for name,value in (provenance or {}).items() if name not in fragments}
                lanes=si.mapped(parents,count,dict(extra,supports=supports))
                if lanes is None:
                    fragments['supports'] = supports[parents].astype(np.float32)
                else:
                    fragments.update(lanes)
                    fragments['supports']=fragments['supports'].astype(np.float32,copy=False)
                fragments['alpha_source_ids'] = parents
                fragments['alpha_references'] = strokes.source_alpha.columns.References(
                    registry,source_xy,alpha_map.copy(),weights,parameters.copy(),
                    np.full(count,alpha_scale,np.float64),np.full(count,code,np.int32))
                if lanes is None and provenance is not None:
                    fragments.update((name,values[parents]) for name,values in provenance.items()
                                     if name not in fragments)
                self.stats['parents'] += count
                self.stats['styled_rows'] += measured.emitted
                self.stats['clip_rows'] += measured.clipped
                return (fragments,count-measured.selected), None
            source_xy = np.empty((count, 2, 2), np.float64)
            weights = np.empty((count, 2), np.float64)
            xy = np.empty((capacity, 2, 3), np.float32)
            world = np.empty((capacity, 2, 3), np.float64)
            wide = np.empty((capacity, 2), np.float32)
            alpha = np.empty_like(wide)
            source = np.empty(capacity, np.int64)
            result = _Output(*_addresses(xy, world, wide, alpha, source, source_xy, weights), capacity)
            started = perf_counter()
            status = stream(ct.byref(args), ct.byref(result))
            metrics['style_stream_seconds'] += perf_counter()-started
            if status:
                reason = {-2:'parent-range', -3:'child-budget', -4:'clip-uncertainty', -5:'clip', -6:'memory'}
                return None, reason.get(status, 'native-input')
            cut = slice(0, int(result.retained))
            source = source[cut]
            references = strokes.source_alpha.columns.References(registry, source_xy, alpha_map.copy(), weights,
                parameters.copy(), np.full(count, alpha_scale, np.float64), np.full(count, code, np.int32))
            fragments = dict(projected=xy[cut], world=world[cut], widths=wide[cut], alphas=alpha[cut],
                             supports=supports[source].astype(np.float32), alpha_references=references,
                             alpha_source_ids=source)
            if provenance is not None:
                fragments.update((name, values[source]) for name, values in provenance.items())
            old_blocks = parents + bool(tail)
            self.stats['parents'] += count
            self.stats['styled_rows'] += result.emitted
            self.stats['clip_rows'] += result.retained
            metrics['style_stream_routes'] += 1
            metrics['style_stream_parents'] += count
            metrics['style_stream_old_blocks'] += old_blocks
            metrics['style_stream_old_ctypes_submissions'] += result.legacy_submissions
            metrics['style_stream_emitted'] += result.emitted
            metrics['style_stream_retained'] += result.retained
            return (fragments, count-result.selected), None

    def create():
        if np.geterr() != _DEFAULT_ERRORS:
            return False
        return Native(pencil, dll)

    from ..._object_core.analytic_visibility import _live_projection

    def steps(segments, parameters, width_map, alpha_map, brush, width_px, alpha_scale, supports, projection,
              width, height, *, provenance=None, dash_pattern=None, dash_arc=None, dash_budget=None,
              _native_routed=None, _parent_clip=None):
        if isinstance(_native_routed, Native) and len(segments):
            if dash_pattern is None:
                strokes._validate_provenance(provenance, len(segments))
                # The chain phase is complete now. A fully off-screen parent
                # behind the eye must not send a whole brush to the slow path.
                # Never trim a crossing or change a surviving source endpoint.
                args = (segments, parameters, width_map, alpha_map, supports)
                tags, clip, dropped = provenance, _parent_clip, 0
                if (_live_projection.get() and clip is not None and np.any(clip[:,:,3] <= 0.)
                        and segments.dtype == np.float64 and np.isfinite(clip).all()):
                    cut = _offscreen_parents(segments, clip, projection, width, height,
                                             brush.get('_projection_padding', 0.))
                    cut &= ((parameters >= 0.) & (parameters <= 1.)).all(axis=1)
                    cut &= (np.abs(width_map) <= 1.e6).all(axis=1)
                    cut &= ((alpha_map >= 0.) & (alpha_map <= 1.)).all(axis=1)
                    if np.any(cut) and not np.all(cut):
                        keep = ~cut
                        dropped = int(np.count_nonzero(cut))
                        args = tuple(item[keep] for item in args)
                        tags = None if tags is None else {key:value[keep] for key,value in tags.items()}
                        clip = clip[keep]
                result, why = _native_routed.solid_route(*args[:4], brush,
                    width_px, alpha_scale, args[4], projection, width, height, tags, clip)
                if result is not None:
                    fragments, outside = result
                    total = len(segments)
                    yield dict(stage='style', backend='cpp-route-stream', sources_done=total, sources_total=total,
                               parent_candidates=total, parent_outside=outside+dropped, emitted_primitives=len(fragments['projected']))
                    return fragments
            else:
                why = 'dash-author'
            key = 'style_stream_fallback_' + why.replace('-', '_')
            metrics[key] = metrics.get(key, 0) + 1
        return (yield from baseline(segments, parameters, width_map, alpha_map, brush, width_px, alpha_scale,
            supports, projection, width, height, provenance=provenance, dash_pattern=dash_pattern, dash_arc=dash_arc,
            dash_budget=dash_budget, _native_routed=_native_routed, _parent_clip=_parent_clip))

    stack.enter_context(patch.object(routed, 'create', create))
    stack.enter_context(patch.object(strokes, '_styled_segments_steps', steps))

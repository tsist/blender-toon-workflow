# SPDX-License-Identifier: GPL-3.0-or-later
"""Private typed bridge from a validated 55 route to ordered native fragments."""

from functools import lru_cache
from hashlib import file_digest
from importlib import import_module
import ctypes as ct
from pathlib import Path
import sys
import sysconfig
from sys import implementation

import numpy as np

_has_pointer_slots=implementation.name=='cpython' and np.dtype(object).itemsize==np.dtype(np.uintp).itemsize


class FaceMaterialTypes:
    """Validate each current column or reuse its exact plain string identities."""

    def __init__(self):
        self._known=None
        self._references=None

    def strings(self,names):
        if not _has_pointer_slots or type(names) is not np.ndarray or names.ndim!=1 or names.dtype.kind!='O':
            return all(isinstance(name,str) for name in names)
        known=self._known
        # NumPy's CPython object dtype stores ordered reference slots. Compare
        # only in-process slot bytes, with pinned string references preventing
        # address reuse. The current object array remains the selector input.
        if known is not None and known.shape==names.shape and names.tobytes()==self._references:
            return True
        if not all(type(name) is str for name in names):
            self._known=None
            self._references=None
            return all(isinstance(name,str) for name in names)
        self._known=names.copy()
        self._known.flags.writeable=False
        self._references=self._known.tobytes()
        return True


class Emit(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ('world', 'width', 'alpha', 'source')]


class Clip(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ('projected', 'world', 'width', 'alpha', 'kept')]


class Cut(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ('ordinal', 'local', 'bits')]


class RouteColumn(ct.Structure):
    _fields_ = [('mask', ct.c_void_p), ('output', ct.c_int64), ('bit', ct.c_uint16)]


class GroupColumn(ct.Structure):
    _fields_ = [('membership', ct.c_void_p), ('first', ct.c_int64), ('end', ct.c_int64), ('whole', ct.c_uint8)]


def bind(path):
    library = ct.CDLL(str(path), winmode=0x800)
    bound = False
    try:
        library.routed_abi.restype = ct.c_uint32
        if library.routed_abi() != 1:
            raise ValueError('Invalid routed ABI')
        ptr, integer, number = ct.c_void_p, ct.c_int64, ct.c_double
        library.emit_solid.argtypes = [integer, ptr, ptr, ptr, ptr, ptr, ptr, ptr, integer,
                                       ptr, ptr, integer, ptr, ptr, integer, number, number, ct.c_bool, integer, Emit]
        library.clip_solid.argtypes = [integer, ptr, ptr, ptr, ptr, number, number, number, Clip]
        library.cut_ordered.argtypes = [integer, ptr, ptr, ptr, ptr, ptr, ptr, ptr, integer, Cut]
        library.route_groups.argtypes = [integer, integer, integer, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr]
        library.route_groups.restype = None
        library.prepare_solid.argtypes = [integer, ptr, ptr, ptr, ptr, number, number, number, ptr, ptr, ptr]
        for name in ('prepare_solid', 'emit_solid', 'clip_solid', 'cut_ordered'):
            getattr(library, name).restype = integer
        bound = True
        return library
    finally:
        if not bound:
            from _ctypes import FreeLibrary
            FreeLibrary(library._handle)


def addresses(*arrays):
    return tuple(array.ctypes.data for array in arrays)


def canvas_projection(points, projection):
    return np.concatenate((points, np.ones((*points.shape[:2], 1))), axis=2) @ projection.T


class Native:
    def __init__(self, preview, dll):
        self.dll = dll
        self.strokes = preview('strokes')
        self.routes = preview('source_routes')
        self.membership = preview('selector_bindings').face_membership
        self.object_fragments = preview('object_fragments')
        self.base_style = self.strokes._styled_segments
        self.base_cut = self.object_fragments._batch_selection
        self.base_routes = self.routes.select_routes
        self.curves = {}
        self.typed_mesh = {}
        self.material_types = {}
        self.stats = dict(style_calls=0, parents=0, styled_rows=0, clip_rows=0, cut_calls=0, cut_rows=0,
                          fallback_style=0, fallback_cut=0, route_calls=0, fallback_routes=0, fallback_reasons={})

    def certificate(self, names):
        key = id(names)
        if key not in self.material_types:
            self.material_types[key] = (names, FaceMaterialTypes())
        return self.material_types[key][1].strings(names)

    def route(self, mesh, groups, wires, *, source_categories=('selected', 'smoothing'),
              include_open=True, visibility='BOTH', checkpoint=None):
        def fallback():
            self.stats['fallback_routes'] += 1
            return self.base_routes(mesh, groups, wires, source_categories=source_categories,
                                    include_open=include_open, visibility=visibility, checkpoint=checkpoint)

        mod = self.routes
        if (not groups or len(groups) > 16 or any(not mod._edge_enabled(group) for group in groups)
                or type(include_open) is not bool or visibility not in mod.CHANNELS + ('BOTH',)
                or len(mesh.raw_kinds) > 2_000_000
                or any(type(array) is not np.ndarray for array in
                       (mesh.raw_kinds, mesh.counts, mesh.faces0, mesh.faces1, mesh.facing))):
            return fallback()
        for wire in wires:
            mod._bool(wire.enabled, 'wire.enabled')
        mod._validate(mesh, groups, wires, _certified_strings=self.certificate)
        predicates = mod._predicate_arrays(mesh)
        profiles = mod._edge_profiles(groups, predicates)
        count = len(mesh.raw_kinds)
        polygon_count = len(mesh.facing)
        kind_gate = np.array(mesh.raw_kinds, np.int8, copy=True)
        if 'smoothing' not in source_categories:
            kind_gate[kind_gate == 3] = 0
        if 'selected' not in source_categories:
            kind_gate[np.isin(kind_gate, [1, 2, 4])] = 0
        if not include_open:
            kind_gate[kind_gate == 2] = 0
        original = (mesh.counts, mesh.faces0, mesh.faces1)
        key = tuple(id(array) for array in original)
        if key in self.typed_mesh:
            typed = self.typed_mesh[key][1]
        else:
            typed = (np.ascontiguousarray(mesh.counts > 0, dtype=np.int64),
                     np.ascontiguousarray(mesh.faces0, dtype=np.int64),
                     np.ascontiguousarray(mesh.faces1, dtype=np.int64))
            if all(type(array) is np.ndarray and not array.flags.writeable for array in original):
                self.typed_mesh[key] = original, typed
        original_mask = np.arange(count) < mesh.original_edge_count
        owners = np.full(count, -1, np.int32)
        sides = np.zeros(count, np.int8)
        output_names = []
        group_rows = []
        route_rows = []
        face_arrays = []
        route_masks = {}
        for gi, group in enumerate(groups):
            if checkpoint is not None:
                checkpoint()
            whole, faces = self.membership(mesh.name, np.asarray(mesh.face_material_names), group, mesh.selector_meta)
            start = len(route_rows)
            if whole or np.any(faces):
                faces = None if whole else np.ascontiguousarray(faces, dtype=bool)
                face_arrays.append(faces)
                for channel in mod.CHANNELS:
                    if not mod._channel_enabled(group, channel):
                        continue
                    layer_slots = {}
                    for route in profiles[gi]:
                        if not route.enabled or route.channel != channel:
                            continue
                        output = -1
                        if group.runtime_enabled and visibility in (channel, 'BOTH'):
                            if route.actual not in layer_slots:
                                layer_slots[route.actual] = len(output_names)
                                output_names.append((gi, group.id, route.slot, route.actual, channel))
                            output = layer_slots[route.actual]
                            mod._need(output_names[output][2] == route.slot,
                                      'edge routes for one actual must share one canonical slot')
                        mask_key = (route.category, route.partition, route.include_open, route.min_angle, route.max_angle)
                        if mask_key not in route_masks:
                            route_masks[mask_key] = np.ascontiguousarray(
                                mod._edge_mask(mesh, predicates, route, original_mask, include_open), dtype=bool)
                        route_rows.append(RouteColumn(route_masks[mask_key].ctypes.data, output,
                                                      mod.EDGE_CATEGORY_BITS[route.category]))
                group_rows.append(GroupColumn(None if whole else faces.ctypes.data, start, len(route_rows), whole))
            else:
                group_rows.append(GroupColumn(None, start, start, 0))
        if len(output_names) * count > 16_000_000:
            return fallback()
        native_groups = (GroupColumn * len(group_rows))(*group_rows)
        native_routes = (RouteColumn * len(route_rows))(*route_rows)
        output_bits = np.zeros((len(output_names), count), np.uint16)
        facing = np.ascontiguousarray(mesh.facing)
        self.dll.route_groups(count, polygon_count, len(group_rows), ct.addressof(native_groups),
                              ct.addressof(native_routes), *addresses(*typed, facing, owners, sides, output_bits))
        selections = []
        current = 0
        for gi in range(len(groups)):
            if checkpoint is not None:
                checkpoint()
            while current < len(output_names) and output_names[current][0] == gi:
                ids = np.flatnonzero(output_bits[current])
                if len(ids):
                    meta = output_names[current]
                    mod._need(type(meta[3]) is str and bool(meta[3]), 'missing exact actual for ' + meta[1] + '/' + meta[2])
                    selections.append(mod.SourceSelection(*meta, ids, sides[ids],
                        np.full(len(ids), mod.EDGE_SOURCE_KIND, np.int8), output_bits[current, ids]))
                current += 1
        self.stats['route_calls'] += 1
        return mod.SelectionResult(kind_gate, owners, sides, tuple(selections))

    def prepared_curves(self, brush):
        w, a = brush['size_curve'], brush['alpha_curve']
        key = id(w), id(a)
        if key in self.curves:
            return self.curves[key][1]
        curves = []
        for original in (w, a):
            if original is None:
                curves.append(np.empty(0))
                continue
            if type(original) not in (list, tuple, np.ndarray):
                return None
            values = np.asarray(original)
            if (values.dtype.kind not in 'iuf' or values.ndim != 1 or not 1 <= len(values) <= 1024
                    or not np.isfinite(values).all() or np.any(abs(values) > 1e6)):
                return None
            curves.append(np.ascontiguousarray(values, dtype=np.float64))
        xy = [np.linspace(0., 1., len(column)) for column in curves]
        knots = np.unique(np.concatenate(xy))
        result = knots, xy[0], curves[0], xy[1], curves[1]
        self.curves[key] = (w, a), result
        return result

    def styled(self, segments, phase, wm, am, brush, width_px, alpha_scale, supports,
               projection, width, height, *, provenance=None, dash_pattern=None, dash_arc=None,
               dash_budget=None, stage_counts=None, _parent_clip=None):
        def fallback(reason):
            self.stats['fallback_style'] += 1
            reasons = self.stats['fallback_reasons']
            reasons[reason] = reasons.get(reason, 0) + 1
            return self.base_style(segments, phase, wm, am, brush, width_px, alpha_scale, supports,
                projection, width, height, provenance=provenance, dash_pattern=dash_pattern, dash_arc=dash_arc,
                dash_budget=dash_budget, stage_counts=stage_counts)

        count = len(segments)
        if type(brush) is not dict:
            return fallback('brush')
        padding = brush.get('_projection_padding', 0.)
        if (not 1 <= count <= 128 or dash_pattern is not None
                or any(type(value) not in (int, float) for value in (width, height, padding, width_px, alpha_scale))
                or not 0 <= padding <= 65536
                or not 0 < width < 1e9 or not 0 < height < 1e9 or not np.isfinite([width_px, alpha_scale]).all()
                or np.geterr()['under'] != 'ignore' or any(mode not in ('warn', 'ignore') for mode in np.geterr().values())):
            return fallback('mode')
        for label, column, shape in (('segments', segments, (count, 2, 3)), ('phase', phase, (count, 2)),
                                     ('width', wm, (count, 2)), ('alpha', am, (count, 2))):
            if (type(column) is not np.ndarray or column.dtype != np.float64 or column.shape != shape
                    or not np.isfinite(column).all() or np.max(abs(column), initial=0.) > 1e50):
                return fallback(label)
        if (np.any((phase < 0.) | (phase > 1.)) or abs(width_px) > 1e9 or abs(alpha_scale) > 1e9
                or np.max(abs(wm), initial=0.) > 1e6 or np.max(abs(am), initial=0.) > 1e6
                or type(supports) is not np.ndarray or supports.shape != (count, 2)):
            return fallback('range')
        prepared = self.prepared_curves(brush)
        if prepared is None:
            return fallback('curves')
        knots, wpos, wcurve, apos, acurve = prepared
        projection = np.asarray(projection, np.float64)
        clip = canvas_projection(segments, projection) if _parent_clip is None else _parent_clip
        if (type(clip) is not np.ndarray or clip.shape != (count, 2, 4) or clip.dtype != np.float64
                or not np.isfinite(clip).all() or not np.all(clip[:, :, 3] > 0.)):
            return fallback('parent_projection')
        packed = tuple(np.ascontiguousarray(row) for row in (segments, clip, phase, wm, am))
        edge_extent = np.max(abs(segments), axis=1)
        clip_extent = edge_extent @ abs(projection[:, :3]).T + abs(projection[:, 3])
        sources = np.empty(count, np.int64)
        source_xy = np.empty((count, 2, 2), np.float64)
        weights = np.empty((count, 2), np.float64)
        selected = self.dll.prepare_solid(count, *addresses(edge_extent, clip_extent, packed[1], packed[2]),
            width, height, padding, *addresses(sources, source_xy, weights))
        if selected < 0:
            return fallback('parent_range')
        sources = sources[:selected]
        source_alpha = self.strokes.source_alpha
        registry = brush.get('_source_alpha_curves')
        code = None
        if (registry is not None and type(alpha_scale) is float and 0. <= alpha_scale <= 1.
                and not np.any((am < 0.) | (am > 1.))):
            code = registry.code(brush['alpha_curve'], source_alpha._PLAIN_CURVE_SCALARS)
        if code is not None:
            references = source_alpha.columns.References(registry, source_xy, am.copy(), weights,
                phase.copy(), np.full(count, alpha_scale, np.float64), np.full(count, code, np.int32))
            reference_ids = np.arange(count, dtype=np.int64)
        else:
            refs = source_alpha.function_references(clip, phase, am, brush['alpha_curve'], alpha_scale,
                                                    width, height, _columns=registry)
            references = []
            reference_ids = np.full(count, -1, np.int64)
            for i, reference in enumerate(refs):
                if reference is not None:
                    reference_ids[i] = len(references)
                    references.append(reference)
        if stage_counts is not None:
            stage_counts['parent_outside'] = count - len(sources)
        if not len(sources):
            self.stats['style_calls'] += 1
            self.stats['parents'] += count
            result = self.strokes._empty_fragments(provenance)
            result['alpha_references'] = references
            return result

        midpoint = bool((len(wcurve) and brush['width_map'] is not None) or
                        (len(acurve) and brush['alpha_map'] is not None))
        capacity = min(65536, (2 if midpoint else 1) * max(len(knots) - 1, 1) * len(sources))
        world = np.empty((capacity, 2, 3), np.float64)
        widths = np.empty((capacity, 2), np.float64)
        alphas = np.empty((capacity, 2), np.float64)
        parent = np.empty(capacity, np.int64)
        emitted = self.dll.emit_solid(len(sources), *addresses(sources, *packed, knots),
            len(knots), *addresses(wpos, wcurve), len(wcurve), *addresses(apos, acurve), len(acurve),
            width_px, alpha_scale, midpoint, capacity, Emit(*addresses(world, widths, alphas, parent)))
        if emitted < 0:
            return fallback('emit')
        world = world[:emitted]
        projected_clip = canvas_projection(world, projection)
        if (not np.isfinite(projected_clip).all() or np.max(abs(projected_clip), initial=0.) > 1e50
                or np.any((abs(projected_clip) < 1e-100) & (projected_clip != 0.))):
            return fallback('child_projection')
        xy = np.empty((emitted, 2, 3), np.float32)
        clipped = np.empty((emitted, 2, 3), np.float64)
        clipped_width = np.empty((emitted, 2), np.float32)
        clipped_alpha = np.empty((emitted, 2), np.float32)
        kept = np.empty(emitted, np.int64)
        retained = self.dll.clip_solid(emitted, *addresses(world, widths, alphas, projected_clip), width, height,
            padding, Clip(*addresses(xy, clipped, clipped_width, clipped_alpha, kept)))
        if retained < 0:
            return fallback('clip')
        self.stats['style_calls'] += 1
        self.stats['parents'] += count
        self.stats['styled_rows'] += emitted
        self.stats['clip_rows'] += retained
        used_parents = parent[kept[:retained]]
        result = dict(projected=xy[:retained], world=clipped[:retained],
                      supports=supports[used_parents].astype(np.float32),
                      alpha_references=references, alpha_source_ids=reference_ids[used_parents],
                      widths=clipped_width[:retained], alphas=clipped_alpha[:retained])
        if provenance is not None:
            result.update({name: values[used_parents] for name, values in provenance.items()})
        return result

    def cut(self, fragments, mesh, mesh_index, channel, partition, line_functions, checkpoint):
        def fallback():
            self.stats['fallback_cut'] += 1
            return self.base_cut(fragments, mesh, mesh_index, channel, partition, line_functions, checkpoint)

        source, masks, world = (fragments[name] for name in ('source_indices', 'category_bits', 'world'))
        if (not all(type(array) is np.ndarray and array.flags.c_contiguous for array in (source, masks, world))
                or source.ndim != 1 or masks.shape != source.shape or world.shape != (len(source), 2, 3)
                or len(source) > 2_000_000
                or source.dtype != np.int64 or masks.dtype != np.uint16 or world.dtype != np.float64
                or any(mode not in ('warn', 'ignore') for mode in np.geterr().values())
                or not self.object_fragments._batch_dot_compatible()):
            return fallback()
        count = len(source)
        active = np.flatnonzero(masks & 3)
        edge = source[active]
        if (edge < 0).any() or (edge >= len(mesh.edges)).any():
            return fallback()
        from_cfg = partition['intervals']
        unique, mapping = np.unique(edge, return_inverse=True)
        grouped = [], []
        limit = int(np.count_nonzero(masks & 0xfffc))
        for j, label in enumerate(('outline', 'object')):
            required = np.zeros(len(unique), dtype=bool)
            required[mapping[(masks[active] & (j + 1)) != 0]] = True
            spans = [self.object_fragments._spans(from_cfg.get((mesh_index, int(edge_id)), {}), channel,
                        label, line_functions) if need else () for edge_id, need in zip(unique, required)]
            if any(type(row) not in (list, tuple) for row in spans):
                return fallback()
            lengths = np.fromiter(map(len, spans), np.int64, count=len(spans))
            offsets = np.empty(len(unique) + 1, np.int64)
            offsets[0] = 0
            np.cumsum(lengths, out=offsets[1:])
            span_count = int(offsets[-1])
            if span_count > self.object_fragments._SPAN_BATCH_LIMIT:
                return fallback()
            try:
                values = np.asarray([endpoint for row in spans for endpoint in row], dtype=np.float64)
            except (TypeError, ValueError, OverflowError):
                return fallback()
            if span_count and (values.shape != (span_count, 2) or not np.isfinite(values).all()):
                return fallback()
            grouped[j].extend((offsets, values.reshape(-1, 2)))
            limit += int(lengths[mapping[(masks[active] & (j + 1)) != 0]].sum())
        if limit > self.object_fragments._SPAN_BATCH_LIMIT:
            return fallback()
        owner = np.full(count, -1, np.int64)
        positions = np.empty((count, 2), np.float64)
        if len(active):
            parents = mesh.vertices[mesh.edges[edge]].astype(np.float64)
            with np.errstate(all='ignore'):
                lengths, u = self.object_fragments._parent_parameters(parents[:, 1] - parents[:, 0],
                                                                      world[active] - parents[:, 0, None])
            if not np.isfinite(u).all() or not np.isfinite(lengths).all():
                return fallback()
            positions[active] = u
            owner[active[lengths != 0.]] = mapping[lengths != 0.]
        ordinals = np.empty(limit, np.int64)
        intervals = np.empty((limit, 2), np.float64)
        bits = np.empty(limit, np.uint16)
        written = 0
        batch = self.object_fragments._FRAGMENT_BATCH
        for start in range(0, count, batch):
            if checkpoint is not None:
                checkpoint()
            stop = min(count, start + batch)
            added = self.dll.cut_ordered(stop - start,
                *addresses(masks[start:stop], owner[start:stop], positions[start:stop], *grouped[0], *grouped[1]),
                limit - written, Cut(*addresses(ordinals[written:], intervals[written:], bits[written:])))
            if added < 0:
                return fallback()
            ordinals[written:written + added] += start
            written += added
        self.stats['cut_calls'] += 1
        self.stats['cut_rows'] += written
        return ordinals[:written], intervals[:written], bits[:written], (bits[:written] & np.uint16(0xfffc)) == 0


_DLL_SHA256 = '69bda68457fe44021ea05d0a4d48a522fe5ba1c19e8889a98eb95cf196586672'


@lru_cache(maxsize=1)
def operation():
    if sys.platform != 'win32' or sysconfig.get_platform() != 'win-amd64' or ct.sizeof(ct.c_void_p) != 8:
        return None
    try:
        path = Path(__file__).resolve(strict=True).with_name('_native_routed') / 'routed_win_amd64.dll'
        if path.resolve(strict=True) != path or not path.is_file():
            return None
        with path.open('rb') as binary:
            if file_digest(binary, 'sha256').hexdigest() != _DLL_SHA256:
                return None
        return bind(path)
    except (AttributeError, OSError, RuntimeError, ValueError):
        return None


def create():
    if np.geterr() != {'divide': 'warn', 'over': 'warn', 'under': 'ignore', 'invalid': 'warn'}:
        return False
    dll = operation()
    if dll is None:
        return False
    return Native(lambda name: import_module(f'{__package__}.{name}'), dll)

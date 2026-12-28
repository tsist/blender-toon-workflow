# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep private perspective Object source columns together through CSR discovery."""

import ctypes as ct
from contextvars import ContextVar
from dataclasses import dataclass
from time import perf_counter
from unittest.mock import patch

import numpy as np


@dataclass(slots=True)
class _Block:
    object_id: str
    pairs: np.ndarray
    original: np.ndarray
    silhouette: np.ndarray
    local: np.ndarray
    support: np.ndarray
    columns: object = None


class _Row:
    """A surviving CSR source references the owned geometry columns by ordinal."""
    __slots__ = ('block', 'index', 'original_edge_id', 'object_id', 'local_surface_domain_both_sides')
    u0, u1 = 0., 1.

    def __init__(self, block, index):
        self.block, self.index = block, index
        self.object_id = block.object_id
        original = int(block.original[index])
        self.original_edge_id = None if original < 0 else original
        self.local_surface_domain_both_sides = bool(block.local[index])

    @property
    def vertex_ids(self):
        a, b = self.block.pairs[self.index]
        return int(a), int(b)

    @property
    def edge_id(self):
        if self.original_edge_id is not None:
            return self.original_edge_id
        a, b = self.vertex_ids
        return f'triangle-diagonal:{min(a,b)}:{max(a,b)}'

    @property
    def kind(self):
        return 'silhouette' if self.block.silhouette[self.index] else 'open'

    @property
    def source(self):
        return self.object_id, self.edge_id, self.kind

    @property
    def world(self):
        return self.block.columns.world[self.index]

    @property
    def xy(self):
        return self.block.columns.xy[self.index]

    @property
    def depth(self):
        return self.block.columns.depth[self.index]

    @property
    def local_surface_domain_side_counts(self):
        names = ('positive', 'negative', 'tangent', 'culled', 'degenerate', 'incident_triangle_edge_occurrences')
        return dict(zip(names, map(int, self.block.support[self.index])),
                    orientation='record.vertex_ids; signed projected cross(edge, third vertex)')

    def original_window(self):
        column = self.block.columns
        a, b = column.interval[self.index]
        w0, w1 = column.clip_w[self.index]
        return float(a), float(b), float(w0), float(w1)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def __getitem__(self, key):
        try:
            return getattr(self, key)
        except AttributeError as error:
            raise KeyError(key) from error

    def __contains__(self, key):
        return hasattr(self, key)

    def legacy(self, packed):
        return packed(self.object_id, self.edge_id, self.original_edge_id, self.vertex_ids, self.kind,
                      self.local_surface_domain_both_sides, tuple(map(int,self.block.support[self.index])),
                      0., 1., self.block.columns, self.index)


class _Rows:
    def __init__(self, blocks):
        self.blocks = tuple(blocks)
        self.count = sum(len(block.pairs) for block in self.blocks)

    def __len__(self):
        return self.count

    def __iter__(self):
        for block in self.blocks:
            for row in range(len(block.pairs)):
                yield _Row(block, row)

    def certified(self, checkpoint=None):
        for block in self.blocks:
            if checkpoint is not None:
                checkpoint()
            if not block.columns.geometry_is_certified():
                return False
        return True

    def legacy(self, packed, block_at=0, first=0):
        for i, block in enumerate(self.blocks[block_at:]):
            for row in range(first if i == 0 else 0, len(block.pairs)):
                yield _Row(block, row).legacy(packed)


class _Input(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ('xy', 'vertices')]
    _fields_ += [(name, ct.c_int64) for name in ('count', 'vertex_offset', 'remaining')]
    _fields_ += [(name, ct.c_double) for name in ('width', 'height', 'margin')]


class _Output(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ('ordinals', 'windows', 'offsets', 'metrics')]
    _fields_ += [('items', ct.POINTER(ct.c_int64))]
    _fields_ += [(name, ct.c_int64) for name in ('admitted', 'consumed', 'status')]


def _project_columns(objects, camera, captured, open_edges, geom, reduce_incidence, checkpoint):
    cp = geom._camera_parameters(camera)
    if not (np.array_equal(cp['view'], np.eye(4)) and np.array_equal(cp['view_projection'], np.eye(4))):
        return None
    blocks, masks, report = [], [], dict(object_count=len(objects), candidate_edges=0, projected_edges=0,
        near_far_rejected=0, near_far_clipped=0, screen_border_clipping='deferred; complete offscreen extent retained',
        normal_domain='actual input triangle geometric winding normals',
        tangent_policy='non-front; explicitly counted', objects=[])
    for obj, mapping in zip(objects, captured, strict=True):
        if checkpoint is not None:
            checkpoint()
        topology = obj.get('_triangle_topology')
        if not obj.get('_object_owned_geometry') or topology is None or any(obj['material_culling']):
            return None
        arrays, vertices = obj['arrays'], obj['world_vertices']
        edges = np.asarray(arrays['edges'])
        ne, nv = len(edges), len(vertices)
        keys, counts, valid = (topology[name] for name in ('keys', 'counts', 'valid'))
        facing = topology['normals'] @ cp['toward_camera']
        if not nv:
            if any(len(column) for column in (edges, mapping, arrays['loop_edge'], obj['world_face_normals'],
                                              keys, counts, valid, facing)):
                return None
            support = np.empty((5, 0), np.int64)
        else:
            support = reduce_incidence(topology, facing, geom._NUMERIC_EPS, checkpoint)
        if support is None:
            return None
        front, positive, negative, tangent, degenerate = support
        valid_count = counts-degenerate
        silhouette = (front > 0) & (valid_count > front)
        opened = (counts == 1) & (valid_count == 1)
        edge_keys, ranks, present = geom._rank_edges(mapping, nv, keys)
        masks.append(geom._parent_masks(ranks, present, silhouette, opened))
        keys_original, ranks, present = edge_keys[:ne], ranks[:ne], present[:ne]
        if not open_edges:
            opened = np.zeros_like(opened)
        candidates = silhouette | opened
        both = (positive > 0) & (negative > 0)
        original_mask = np.zeros(ne, np.bool_)
        original_mask[present] = candidates[ranks[present]]
        original_ids = np.flatnonzero(original_mask)
        represented = np.zeros(len(keys), np.bool_)
        represented[ranks[present]] = True
        virtual = np.flatnonzero(candidates & ~represented)
        _, inverse, original_counts = np.unique(keys_original, return_inverse=True, return_counts=True)
        nonmanifold_original = (np.flatnonzero(present & (counts[np.minimum(ranks, max(0, len(keys)-1))] > 2))
                                if len(keys) else np.empty(0, np.int64))
        polygon_counts = np.bincount(np.asarray(arrays['loop_edge']), minlength=ne)
        polygon_normals = obj['world_face_normals']
        polygon_facing = polygon_normals @ cp['toward_camera']
        polygon_valid = np.linalg.norm(polygon_normals, axis=1) > 0
        nonmanifold = keys[counts > 2]
        detail = dict(obj['_geometry_diagnostics'], object_id=obj['id'], edge_count=ne, triangle_edge_count=len(keys),
            candidate_count=len(original_ids)+len(virtual), silhouette_count=int(silhouette.sum()), open_count=int(opened.sum()),
            original_edge_candidate_count=len(original_ids), internal_diagonal_candidate_count=len(virtual),
            local_both_side_candidate_count=int(both[ranks[original_ids]].sum()+both[virtual].sum()),
            local_surface_domain_method='culling-aware incident triangle projected side; no candidate removal',
            loose_edge_ids=np.flatnonzero(polygon_counts == 0).tolist(), nonmanifold_edge_ids=nonmanifold_original.tolist(),
            nonmanifold_triangle_edge_vertex_ids=(
                np.column_stack((nonmanifold//nv, nonmanifold%nv)).tolist() if len(nonmanifold) else []),
            duplicate_original_edge_ids=np.flatnonzero(original_counts[inverse] > 1).tolist(),
            zero_area_triangle_ids=topology['zero_area_triangle_ids'],
            tangent_triangle_ids=np.flatnonzero(valid & (np.abs(facing) <= geom._NUMERIC_EPS)).tolist(),
            tangent_face_ids=np.flatnonzero(polygon_valid & (np.abs(polygon_facing) <= geom._NUMERIC_EPS)).tolist(),
            tangent_face_ids_scope='preserved polygon-normal diagnostic only; not used for classification',
            culled_open_edge_ids=[])
        report['objects'].append(detail)
        count = detail['candidate_count']
        report['candidate_edges'] += count
        if not count:
            continue
        pairs = np.concatenate((edges[original_ids], np.column_stack((keys[virtual]//nv, keys[virtual]%nv))))
        unified = np.concatenate((ranks[original_ids], virtual))
        original_edges = np.concatenate((original_ids, np.full(len(virtual), -1, np.int64)))
        # The adapter's preliminary camera is identity. Only near/far selection
        # and diagnostics survive; the real perspective projection is done below.
        preliminary, alive = geom._depth_intervals(-vertices[pairs,2], cp['near'], cp['far'])
        report['near_far_rejected'] += count-int(alive.sum())
        accepted = preliminary[alive]
        report['near_far_clipped'] += int(np.count_nonzero((accepted[:,0]!=0)|(accepted[:,1]!=1)))
        if not np.any(alive):
            continue
        pair = np.ascontiguousarray(pairs[alive], np.int64)
        ranks_kept = unified[alive]
        forward = pair[:,0] <= pair[:,1]
        a, b = positive[ranks_kept], negative[ranks_kept]
        side_columns = np.column_stack((np.where(forward,a,b), np.where(forward,b,a), tangent[ranks_kept],
                                        np.zeros(len(pair), np.int64), degenerate[ranks_kept], counts[ranks_kept]))
        blocks.append(_Block(obj['id'], pair, original_edges[alive], silhouette[ranks_kept], both[ranks_kept], side_columns))
        report['projected_edges'] += len(pair)
    return _Rows(blocks), report, masks



_run_ax=None
def _chords_ax(block,points,mvp,near,far,minimum,width,height,adapter):
    if _run_ax is None:return None
    try:
        return _submit_ax(block,points,mvp,near,far,minimum,width,height,adapter)
    except (MemoryError,FloatingPointError,OverflowError):
        return None

def _submit_ax(block,points,mvp,near,far,minimum,width,height,adapter):
    pairs=block.pairs
    if (type(points) is not np.ndarray or points.dtype!=np.float64 or points.ndim!=2
        or points.shape[1]!=3 or not 0<len(points)<=2000000
        or type(mvp) is not np.ndarray or mvp.shape!=(4,4) or mvp.dtype!=np.float64
        or type(pairs) is not np.ndarray or pairs.dtype!=np.int64 or pairs.ndim!=2
        or pairs.shape[1]!=2 or not 64<=len(pairs)<=65536
        or type(width) is not int or type(height) is not int
        or type(minimum) not in (float,np.float64)
        # A dot initialized with +0 may differ from the first product only
        # when every term, including the final translation, is negative zero.
        or (mvp[0,3]==0. and np.signbit(mvp[0,3]))
        or (mvp[1,3]==0. and np.signbit(mvp[1,3]))
        or not (mvp.flags.c_contiguous or mvp.flags.f_contiguous) or not mvp.flags.aligned
        or any(not col.flags.c_contiguous or not col.flags.aligned for col in (points,pairs))
        or np.geterr()!={'divide':'warn','over':'warn','under':'ignore','invalid':'warn'}):

        return None
    try:
        n=len(pairs)
        mvp=np.ascontiguousarray(mvp)
        params=np.asarray([near,far,minimum,width,height],np.float64)
        out=tuple(np.empty(shape,np.float64) for shape in
                ((n,2,3),(n,2,2),(n,2),(n,2),(n,2)))
        job=(ct.c_int64*13)(len(points),n,*(x.ctypes.data for x in (points,pairs,mvp,params,*out)),0,0)
        if not _run_ax(job):

            return None

        columns=adapter._SourceColumns(*out[:3],interval=out[3],clip_w=out[4])
        return _Block(block.object_id,block.pairs.copy(),block.original.copy(),
                      block.silhouette.copy(),block.local.copy(),block.support.copy(),columns)
    except (MemoryError,FloatingPointError,OverflowError):

        return None

def _clip_sources(records, meshes, object_mesh, mvp, parameters, minimum, width, height, geometry, adapter, checkpoint):
    result = []
    stats = dict(clipped=0, rejected=0)
    near, far = float(parameters['w_near']), float(parameters['w_far'])
    for block in records.blocks:
        if checkpoint is not None:
            checkpoint()
        points = np.asarray(meshes[object_mesh[block.object_id]]['vertices'], dtype=np.float64)
        fast_ax=_chords_ax(block,points,mvp,near,far,minimum,width,height,adapter)
        if checkpoint is not None:checkpoint()
        if fast_ax is not None:
            result.append(fast_ax)
            continue
        ends = points[block.pairs]
        clip = geometry._chord_transform(ends,mvp)
        intervals, alive = geometry._depth_intervals(clip[:,:,3],near,far)
        keep = alive & (intervals[:,1] > intervals[:,0])
        stats['rejected'] += len(keep)-int(keep.sum())
        if not keep.any():
            continue
        windows = intervals[keep]
        stats['clipped'] += int(np.count_nonzero((windows[:,0]!=0.)|(windows[:,1]!=1.)))
        child = geometry._chord_transform(geometry._chord_points(ends[keep],windows),mvp)
        w = child[:,:,3]
        adapter._need(bool(np.isfinite(child).all()) and bool(np.all(w>0)),
                      'Object perspective clipped source has nonpositive homogeneous w')
        ndc = child[:,:,:2]/w[:,:,None]
        reciprocal = minimum/w
        world = np.concatenate((ndc,(reciprocal-2.)[:,:,None]),axis=2)
        xy = (ndc+1.)*[width/2,height/2]
        depth = 2.-reciprocal
        columns = adapter._SourceColumns(world, xy, depth, interval=windows, clip_w=w)
        result.append(_Block(block.object_id, block.pairs[keep], block.original[keep], block.silhouette[keep],
                             block.local[keep], block.support[keep], columns))
    return _Rows(result), {}, stats


def install(pencil, dll, stack, metrics):
    adapter = pencil('object_adapter')
    geometry = pencil('_object_core.geometry')
    support = pencil('_object_core.source_support')
    native_grid = pencil('_object_core.native_grid')
    hidden = pencil('_object_core.hidden_categories')
    packed = pencil('_object_core.source_records')._PackedSource
    discover_before = native_grid.discover
    project_before = adapter.classify_project
    sources_before = adapter._perspective_sources
    classify_before = adapter._prepare_classification
    certify_before = hidden._owned_projection_is_certified
    perspective = ContextVar('toon_source_stream_perspective', default=False)
    abi = dll.toon_grid_source_abi
    abi.argtypes = []
    abi.restype = ct.c_uint32
    if abi() != 1:
        raise RuntimeError('Unexpected column source ABI')
    query = dll.toon_grid_source_query
    query.argtypes = [ct.c_void_p, ct.POINTER(_Input), ct.POINTER(_Output)]
    query.restype = ct.c_int
    metrics.update(source_stream_sources=0, source_stream_pages=0, source_stream_pairs=0,
                   source_stream_native_seconds=0., source_stream_columns_seconds=0.,
                   source_stream_projection_seconds=0., source_stream_fallbacks=0)

    def classify(*args, **kwargs):
        active = args[5] if len(args) > 5 else kwargs.get('perspective')
        token = perspective.set(active is True)
        try:
            return classify_before(*args, **kwargs)
        finally:
            perspective.reset(token)

    def project(objects, camera, include_open=True, *, checkpoint=None, _compact_sources=False,
                _captured_edges=None, _parent_rows=None):
        if perspective.get() and _compact_sources and _captured_edges is not None and _parent_rows is None:
            start = perf_counter()
            result = _project_columns(objects, camera, _captured_edges, include_open, geometry, support.reduce_incidence, checkpoint)
            metrics['source_stream_columns_seconds'] += perf_counter()-start
            if result is not None:
                return result
        return project_before(objects, camera, include_open, checkpoint=checkpoint, _compact_sources=_compact_sources,
                              _captured_edges=_captured_edges, _parent_rows=_parent_rows)

    def sources(records, meshes, object_mesh, mvp, parameters, w_min,width,height,checkpoint=None,*,_compact_sources=False):
        if isinstance(records, _Rows):
            start = perf_counter()
            result = _clip_sources(records, meshes, object_mesh, mvp, parameters, w_min,width,height,
                                   geometry, adapter, checkpoint)
            metrics['source_stream_projection_seconds'] += perf_counter()-start
            return result
        return sources_before(records, meshes, object_mesh, mvp, parameters, w_min,width,height,checkpoint,
                              _compact_sources=_compact_sources)

    def certify(records, checkpoint):
        if isinstance(records, _Rows):
            return records.certified(checkpoint)
        return certify_before(records, checkpoint)

    def discover(library, index, records, cp, margin, max_pairs, stats, checkpoint):
        if not isinstance(records, _Rows):
            yield from discover_before(library,index,records,cp,margin,max_pairs,stats,checkpoint)
            return
        if (library is not dll or type(max_pairs) is not int or not 0 <= max_pairs <= 10_000_000
                or native_grid._DEFAULT_NUMPY_ERRORS != np.geterr() or not records.certified(checkpoint)):
            metrics['source_stream_fallbacks'] += 1
            yield from discover_before(library,index,list(records.legacy(packed)),cp,margin,max_pairs,stats,checkpoint)
            return
        grid = native_grid._Grid(index, library)
        if grid.context is None:
            metrics['source_stream_fallbacks'] += 1
            yield from discover_before(library,index,list(records.legacy(packed)),cp,margin,max_pairs,stats,checkpoint)
            return
        block_size = native_grid._BATCH
        ordinals = np.empty(block_size, np.int64)
        windows = np.empty((block_size,2), np.float64)
        offsets = np.empty(block_size+1, np.int64)
        profile = np.empty((block_size,4), np.int64)
        native_outputs = tuple(arr.ctypes.data for arr in (ordinals,windows,offsets,profile))
        try:
            for block_index, block in enumerate(records.blocks):
                cursor = 0
                base = index.offsets[block.object_id]
                xy = block.columns.xy
                while cursor < len(block.pairs):
                    if checkpoint is not None:
                        checkpoint()
                    active = slice(cursor,cursor+block_size)
                    points, support_ids = xy[active], block.pairs[active]
                    offered = _Input(points.ctypes.data, support_ids.ctypes.data,len(points),base,max_pairs-stats['pairs'],
                                     cp['width'], cp['height'], margin)
                    answer = _Output(*native_outputs)
                    started = perf_counter()
                    ok = query(grid.context,ct.byref(offered),ct.byref(answer))
                    metrics['source_stream_native_seconds'] += perf_counter()-started
                    if ok:
                        pairs = native_grid._read(answer.items,int(offsets[answer.admitted]))
                        metrics['source_stream_pages'] += 1
                        metrics['source_stream_pairs'] += len(pairs)
                        metrics['source_stream_sources'] += answer.admitted
                        stats['offscreen_rejected'] += answer.consumed-answer.admitted
                        cache = index._stats
                        for i in range(answer.admitted):
                            raw, hit, mem, entries = map(int,profile[i])
                            cache['query_cache_hits' if hit else 'query_cache_misses'] += 1
                            cache['query_cache_peak_array_bytes'] = max(cache['query_cache_peak_array_bytes'], mem)
                            cache['query_cache_peak_entries'] = max(cache['query_cache_peak_entries'], entries)
                            ids = pairs[offsets[i]:offsets[i+1]]
                            stats['pairs'] += raw
                            geometry._require(stats['pairs'] <= max_pairs,native_grid._BUDGET_ERROR)
                            stats['support_pairs_excluded'] += raw-len(ids)
                            row = cursor+int(ordinals[i])
                            yield _Row(block,row),xy[row],tuple(map(float,windows[i])),ids
                        cursor += answer.consumed
                        if answer.status in (0,1) and answer.consumed:
                            continue
                    metrics['source_stream_fallbacks'] += 1
                    grid.restore()
                    suffix = records.legacy(packed,block_index,cursor)
                    yield from native_grid._scalar(index,suffix,cp,margin,max_pairs,stats,checkpoint,
                                                   first_checkpoint_done=True)
                    return
        finally:
            library.grid_close(grid.context)

    for module, key, implementation in ((adapter,'_prepare_classification',classify),(adapter,'classify_project',project),
            (adapter,'_perspective_sources',sources),(hidden,'_owned_projection_is_certified',certify),
            (native_grid,'discover',discover)):
        stack.enter_context(patch.object(module,key,implementation))

# SPDX-License-Identifier: GPL-3.0-or-later
"""Submit projected triangles and exact orthographic intervals together."""

import ctypes as ct
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from ...object_job.frame_coverage.descriptor import _Block, prepare_source_columns
from ...object_job.frame_coverage.frame_hooks import _ROW_DTYPE, _View as CoverageView
from ...object_job.frame_projection import _Camera, _Object, _View as ProjectionView, _host_projection_matches, describe
from ...object_job.frame_projection.borrow import Destructor, Lease
from ...object_job.interval_output.native_exact import Stats
from ...object_job.ortho_output.projection import accepts
from ...object_job.source_stream.stream_hooks import _Rows
from ...viewport.capture_prepare import active_batch


I, P, F = ct.c_int64, ct.c_void_p, ct.c_double


class _Limits(ct.Structure):
    _fields_ = [(name, I) for name in ('cache_entries', 'cache_bytes', 'pair_limit', 'piece_limit', 'coverage_bytes', 'workers')]
    _fields_ += [(name, F) for name in ('margin', 'near', 'far')]


class _Output(ct.Structure):
    _fields_ = [('projection', ProjectionView), ('coverage', CoverageView), ('exact', Stats),
                ('projection_seconds', F), ('coverage_seconds', F), ('status', I)]


@dataclass(frozen=True, slots=True)
class FrameResult:
    index: object
    view: _Output
    lease: Lease

    def rows(self):
        coverage = self.view.coverage
        return self.lease.array(coverage.rows, _ROW_DTYPE, (coverage.count,))

    def exact_candidates(self):
        coverage = self.view.coverage
        start = ct.cast(coverage.exact, P).value
        return self.lease.array(start, np.int64, (coverage.exact_count,))


def _bind(dll, name, result, *parameters):
    function = getattr(dll, name)
    function.argtypes = list(parameters)
    function.restype = result
    return function


class OrthoFrameJob:
    def __init__(self, pencil, dll, metrics, *, projection_workers=4, projection_bytes=192*1024**2,
                 workers=4, coverage_bytes=48*1024**2):
        if not 1 <= projection_workers <= 8 or not 1024**2 <= projection_bytes <= 256*1024**2:
            raise ValueError('Unsupported orthographic projection limits')
        if not 1 <= workers <= 6 or not 1024**2 <= coverage_bytes <= 128*1024**2:
            raise ValueError('Unsupported exact coverage limits')
        if _bind(dll, 'toon_ortho_frame_job_abi', ct.c_uint32)() != 1:
            raise RuntimeError('Unexpected orthographic frame job ABI')
        self._submit = _bind(dll, 'toon_ortho_frame_job_submit', P, ct.POINTER(_Object), I, ct.POINTER(_Camera),
                             ct.POINTER(_Block), I, P, ct.POINTER(_Limits), P, ct.POINTER(_Output))
        self._submit_streamed = _bind(dll, 'toon_ortho_frame_job_submit_streamed', P,
                                      P, ct.POINTER(_Block), I, P, ct.POINTER(_Limits), P, ct.POINTER(_Output))
        self._destroy = Destructor(dll, 'toon_ortho_frame_job_close')
        self._compatible = _host_projection_matches()
        self._expected_errors = pencil('_object_core.compact_projected')._EXPECTED_ERRORS
        self._cancelled = pencil('phase_jobs').PhaseCancelled
        self._projection_workers, self._projection_bytes = projection_workers, projection_bytes
        self._workers, self._coverage_bytes = workers, coverage_bytes
        self._metrics = metrics
        metrics.update(streamed_projection_native_calls=0, ortho_frame_job_calls=0, ortho_frame_job_declines=0, ortho_frame_job_input_seconds=0.,
                       ortho_frame_job_projection_seconds=0., ortho_frame_job_coverage_seconds=0.,
                       ortho_frame_job_publish_seconds=0., ortho_frame_job_peak_retained_bytes=0)

    def submit(self, objects, camera, records, cp, margin, index_type, stats, checkpoint=None, *,
               merge=False, cancel=None, sources_certified=False):
        if (not self._compatible or merge or not objects or type(records) is not _Rows or not records.blocks
                or not accepts(camera, records) or self._expected_errors != np.geterr()
                or not np.isfinite(margin) or margin < 0.):
            return None
        started = perf_counter()
        if not sources_certified and not records.certified(checkpoint):
            return None
        input_geometry = describe(objects, checkpoint)
        if input_geometry is None:
            return None
        meshes, offsets, domains, owners = input_geometry
        source_blocks = (_Block*len(records.blocks))()
        retained_sources = []
        for i, block in enumerate(records.blocks):
            columns = prepare_source_columns(block)
            if columns is None or block.object_id not in domains:
                return None
            source_blocks[i] = _Block(*(column.ctypes.data for column in columns), len(columns[0]),
                                      offsets[block.object_id], domains[block.object_id])
            retained_sources.append(columns)
        mv, mvp = (np.require(cp[key], dtype=np.float64, requirements=['C', 'A']) for key in ('view', 'view_projection'))
        width, height = cp['width'], cp['height']
        xmin = ymin = -margin
        xmax, ymax = width + margin, height + margin
        grid_px, max_refs = 4, 20_000_000
        nx = max(1, int(np.ceil((xmax-xmin)/grid_px)))
        ny = max(1, int(np.ceil((ymax-ymin)/grid_px)))
        if nx*ny > max_refs:
            return None
        polygons = np.asarray([obj['arrays'].get('triangle_polygon') is not None for obj in objects], np.uint8)
        projection = _Camera(mv.ctypes.data, mvp.ctypes.data, width, height, xmin, ymin, xmax, ymax, grid_px,
                             nx, ny, max_refs, self._projection_bytes, self._projection_workers)
        limits = _Limits(4096, 32*1024**2, 10_000_000, 100_000, self._coverage_bytes, self._workers,
                         margin, cp['near'], cp['far'])
        out = _Output()
        metrics = self._metrics
        metrics['ortho_frame_job_input_seconds'] += perf_counter()-started
        handle = None
        capture = active_batch.get()
        streamed = capture.projection if capture is not None else None
        if streamed is not None:
            projected, status = streamed.finish(cp, margin, meshes)
            if status == -1:
                raise self._cancelled('Streamed viewport projection cancelled')
            if projected:
                try:
                    handle = self._submit_streamed(projected, source_blocks, len(retained_sources),
                                                   polygons.ctypes.data, ct.byref(limits), cancel, ct.byref(out))
                    if handle:
                        projected = None
                        streamed.adopt()
                        metrics['streamed_projection_native_calls'] += 1
                    elif out.status == -1:
                        raise self._cancelled('Streamed viewport coverage cancelled')
                finally:
                    if projected:
                        streamed.api.close_frame(projected)
        if not handle:
            handle = self._submit(meshes, len(owners), ct.byref(projection), source_blocks, len(retained_sources),
                                  polygons.ctypes.data, ct.byref(limits), cancel, ct.byref(out))
        if not handle:
            if out.status == -1:
                raise self._cancelled('Orthographic frame job cancelled')
            metrics['ortho_frame_job_declines'] += 1
            return None
        lease = Lease(handle, self._destroy)
        try:
            if checkpoint is not None:
                checkpoint()
            started = perf_counter()
            index = _borrow_index(index_type, cp, projection, limits, out.projection, lease, offsets, domains, stats)
            out._lease = lease
            metrics['ortho_frame_job_calls'] += 1
            metrics['ortho_frame_job_projection_seconds'] += out.projection_seconds
            metrics['ortho_frame_job_coverage_seconds'] += out.coverage_seconds
            metrics['ortho_frame_job_publish_seconds'] += perf_counter()-started
            metrics['ortho_frame_job_peak_retained_bytes'] = max(metrics['ortho_frame_job_peak_retained_bytes'],
                                                                 out.projection.bytes + out.coverage.output_bytes)
            return FrameResult(index, out, lease)
        finally:
            # Future traceback retention must not keep the temporary ownership.
            index = out = lease = None


def _borrow_index(index_type, cp, definition, limits, view, lease, offsets, domains, stats):
    # The stock index's query methods also serve Python residual replays. Only
    # the constructor's C++ arrays are supplied here, with the same grid state.
    index = object.__new__(index_type)
    index.cp, index.grid_px = cp, definition.pixel
    index._query_cache, index._query_cache_bytes = {}, 0
    index._query_cache_limit, index._query_cache_entry_limit = limits.cache_bytes, limits.cache_entries
    index._stats = stats
    index.xmin, index.ymin, index.xmax, index.ymax = definition.xmin, definition.ymin, definition.xmax, definition.ymax
    index.nx, index.ny = definition.nx, definition.ny
    index.offsets, index.domains = offsets, domains
    n = view.count
    index.xy = lease.array(view.xy, np.float64, (n, 3, 2))
    index.depth = lease.array(view.depth, np.float64, (n, 3))
    index.bounds = lease.array(view.bounds, np.float64, (n, 4))
    index.vertices = index.support_vertices = lease.array(view.vertices, np.int64, (n, 3))
    index.domain = lease.array(view.domain, np.int32, (n,))
    index.source_object_index = lease.array(view.object, np.int32, (n,))
    index.source_triangle_index = lease.array(view.source, np.int32, (n,))
    index.starts = lease.array(view.starts, np.int64, (index.nx*index.ny+1,))
    index.items = lease.array(view.items, np.int64, (view.references,))
    stats.update(query_cache_hits=0, query_cache_misses=0, query_cache_peak_array_bytes=0, query_cache_peak_entries=0,
                 triangle_count=n)
    stats['world_degenerate_triangles'] += view.degenerates
    if n:
        stats['grid_references'] = view.references
        stats['grid_bytes'] = index.starts.nbytes+index.items.nbytes
    return index

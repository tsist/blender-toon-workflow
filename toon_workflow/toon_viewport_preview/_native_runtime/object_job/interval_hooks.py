# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep the certified coverage and nearest-domain solve in one DLL call."""

import ctypes as ct
from time import perf_counter
from unittest.mock import patch

import numpy as np


class _Input(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ('starts', 'front_lo', 'front_hi', 'front', 'intervals', 'lo', 'hi',
                                                'g0', 'g1', 'domains', 'source', 'local')]
    _fields_ += [(name, ct.c_int64) for name in ('edges', 'pairs', 'limit')]


class _Output(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ('blocked_offsets', 'visible_offsets', 'category_offsets',
                'single_counts', 'blocked', 'visible', 'back_lo', 'back_hi', 'category_spans', 'failed', 'back',
                'failed_back', 'certified', 'categories')]
    _fields_ += [(name, ct.c_int64) for name in ('category_capacity', 'certified_count', 'unresolved_count', 'crossings')]


def install(pencil, dll, stack, metrics):
    native = pencil('_object_core.native_intervals')
    previous = native.merge_edges
    export = dll.toon_object_interval_job
    export.argtypes = [ct.POINTER(_Input), ct.POINTER(_Output)]
    export.restype = ct.c_int
    abi = dll.toon_object_interval_job_abi
    abi.argtypes = []
    abi.restype = ct.c_uint32
    if abi() != 1:
        raise RuntimeError('Unexpected Object interval job ABI')
    metrics.update(object_interval_batches=0, object_interval_pair_rows=0, object_interval_sources=0,
                   object_interval_certified=0, object_interval_unresolved=0, object_interval_root_events=0,
                   object_interval_seconds=0., object_interval_fallback_batches=0)

    def merged(library, starts, lo, hi, front, intervals, limit, back_inputs, checkpoint=None, *, domain_inputs=None):
        def fallback():
            metrics['object_interval_fallback_batches'] += 1
            return previous(library, starts, lo, hi, front, intervals, limit, back_inputs, checkpoint,
                            domain_inputs=domain_inputs)

        count, pairs = len(intervals), len(front)
        fits = native._array
        if (library is not dll or back_inputs is None or domain_inputs is None
                or not 0 < count <= native._MAX_BATCH_EDGES or pairs > native._MAX_BATCH_PAIRS
                or not 0 < limit <= np.iinfo(np.int64).max or not fits(starts, np.int64, (count+1,))
                or not native._valid_offsets(starts, pairs)
                or not fits(lo, np.float64, (pairs,)) or not fits(hi, np.float64, (pairs,))
                or not fits(front, np.bool_, (pairs,)) or not fits(intervals, np.float64, (count, 2))
                or not np.isfinite(intervals).all() or np.any(intervals[:, 0] > intervals[:, 1])):
            return fallback()
        back_data = tuple(np.ascontiguousarray(value) for value in back_inputs)
        domains, source, local = domain_inputs
        if (len(back_data) != 4 or not all(fits(value, np.float64, (pairs,)) for value in back_data)
                or not fits(domains, np.int32, (pairs,)) or not fits(source, np.int32, (count,))
                or not fits(local, np.uint8, (count,))):
            return fallback()
        if checkpoint is not None:
            checkpoint()
        blocked_offsets = np.empty(count+1, np.int64)
        visible_offsets = np.empty(count+1, np.int64)
        category_offsets = np.empty(count+1, np.int64)
        single = np.empty(count, np.int64)
        blocked = np.empty((pairs, 2), np.float64)
        visible = np.empty((pairs+count, 2), np.float64)
        back_lo = np.empty(pairs, np.float64)
        back_hi = np.empty(pairs, np.float64)
        # The original endpoint-only proof needed 2*pairs+visible_count.
        # Certified crossing events share a bounded extra output reserve.
        capacity = 4*pairs+count
        spans = np.empty((capacity, 2), np.float64)
        failed = np.empty(count, np.uint8)
        back = np.empty(pairs, np.bool_)
        failed_back = np.empty(count, np.uint8)
        certified = np.empty(count, np.uint8)
        categories = np.empty(capacity, np.uint8)
        arguments = (starts, lo, hi, front, intervals, *back_data, domains, source, local)
        outputs = (blocked_offsets, visible_offsets, category_offsets, single, blocked, visible, back_lo,
                   back_hi, spans, failed, back, failed_back, certified, categories)
        job = _Input(*(x.ctypes.data for x in arguments), count, pairs, limit)
        answer = _Output(*(x.ctypes.data for x in outputs), capacity)
        entered = perf_counter()
        ok = export(ct.byref(job), ct.byref(answer))
        metrics['object_interval_seconds'] += perf_counter()-entered
        if not ok:
            return fallback()
        metrics['object_interval_batches'] += 1
        metrics['object_interval_pair_rows'] += pairs
        metrics['object_interval_sources'] += count
        metrics['object_interval_certified'] += answer.certified_count
        metrics['object_interval_unresolved'] += answer.unresolved_count
        metrics['object_interval_root_events'] += answer.crossings
        labels = ('outline', 'object')
        results = []
        for row in range(count):
            if failed[row]:
                results.append(None)
                continue
            first, last = blocked_offsets[row:row+2]
            blocks = list(map(tuple, blocked[first:last].tolist()))
            first, last = visible_offsets[row:row+2]
            visible_row = list(map(tuple, visible[first:last].tolist()))
            if certified[row]:
                first, last = category_offsets[row:row+2]
                pieces = [(a,b,labels[k]) for (a,b), k in zip(spans[first:last].tolist(), categories[first:last].tolist())]
                back_row = native.CertifiedVisible(pieces, int(single[row]))
            elif failed_back[row]:
                back_row = None
            else:
                selection = slice(starts[row], starts[row+1])
                back_row = back_lo[selection], back_hi[selection], back[selection]
            results.append((blocks, visible_row, back_row))
        return results

    stack.enter_context(patch.object(native, 'merge_edges', merged))

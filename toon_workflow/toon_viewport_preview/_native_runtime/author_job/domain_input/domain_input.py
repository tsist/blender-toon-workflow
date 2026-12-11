# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare one ordered native chain domain without building endpoint names."""

from collections.abc import Sequence
import ctypes as ct
from time import perf_counter
from unittest.mock import patch

import numpy as np


P, I = ct.c_void_p, ct.c_int32
MAX_SOURCES = 100_000
ROW_LIMIT = np.iinfo(np.int32).max
DECLINE = {
    2: 'invalid_input', 3: 'nonfinite_weld', 4: 'invalid_projection', 5: 'projection_conflict',
    6: 'invalid_chord', 7: 'sum_overflow', 8: 'allocation', 9: 'subnormal_chord',
}


class Chunk(ct.Structure):
    _fields_ = [('endpoints', P), ('xy', P), ('w', P), ('start', I), ('count', I)]


class Output(ct.Structure):
    _fields_ = [(name, P) for name in ('rows', 'codes', 'ranks', 'xy', 'w', 'chord', 'vertices')]
    _fields_ += [('capacity', I), ('vertex_count', I), ('chord_sum', ct.c_double)]


class VertexNames(Sequence):
    """Names are used by the legacy chain path and diagnostic output."""

    def __init__(self, vertices, mesh, welded, metrics):
        self._vertices = vertices
        self._prefix = 'owned-world:' if welded else f'mesh:{mesh}/vertex:'
        self._welded = welded
        self._metrics = metrics

    def __len__(self):
        return len(self._vertices)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        vertex = self._vertices[index]
        self._metrics['domain_input_names_requested'] += 1
        if self._welded:
            return self._prefix + ','.join(float(axis).hex() for axis in vertex)
        return self._prefix + str(int(vertex))


def pack_chunks(chunks, welded):
    descriptors, storage = [], []
    total = 0
    for chunk in chunks:
        count = len(chunk.edge)
        start = int(chunk.start)
        if not count or start != chunk.start or start < 0 or start + count - 1 > ROW_LIMIT or count > MAX_SOURCES - total:
            return None
        shape = (count, 2, 3) if welded else (count, 2)
        values = chunk.world if welded else chunk.vertex
        if np.shape(values) != shape or np.shape(chunk.xy) != (count, 2, 2) or np.shape(chunk.w) != (count, 2):
            return None
        columns = (np.require(values, np.float64 if welded else np.int64, ('C', 'A')),
                   np.require(chunk.xy, np.float64, ('C', 'A')), np.require(chunk.w, np.float64, ('C', 'A')))
        descriptors.append(Chunk(*(column.ctypes.data for column in columns), start, count))
        storage.extend(columns)
        total += count
    if not total:
        return None
    return (Chunk * len(descriptors))(*descriptors), storage, total


def install(pencil, dll, stack, metrics, *, cancel_address=None, request_cancel_address=None):
    boundary = pencil('device_boundary')
    cancelled = pencil('phase_jobs').PhaseCancelled
    original = boundary.numeric_domain
    abi = dll.toon_domain_input_abi
    abi.argtypes, abi.restype = [], ct.c_uint
    if abi() != 1:
        raise RuntimeError('Unknown native chain domain input ABI')
    assemble = dll.toon_domain_input
    assemble.argtypes, assemble.restype = [ct.POINTER(Chunk), I, I, ct.POINTER(Output), P], I
    metrics.update(domain_input_batches=0, domain_input_sources=0, domain_input_names_requested=0,
                   domain_input_prepare_seconds=0., domain_input_native_seconds=0., domain_input_declines={})

    def build(name, chunks, control, pixel_scale, checkpoint):
        def fallback(reason):
            declines = metrics['domain_input_declines']
            declines[reason] = declines.get(reason, 0) + 1
            return original(name, chunks, control, pixel_scale, checkpoint)

        checkpoint()
        if control['policy'].get('seam_tokens') or control['max_gap_px'] * pixel_scale != 0.:
            return fallback('named_seam_or_gap')
        if not chunks:
            return fallback('invalid_input')
        started = perf_counter()
        welded = bool(chunks[0].welded)
        packed = pack_chunks(chunks, welded)
        if packed is None:
            return fallback('invalid_input')
        descriptors, retained_inputs, count = packed
        rows, ends, order = (np.empty(count, np.int32), np.empty((count, 2), np.int32), np.empty(count, np.int32))
        xy, w, chord = np.empty((count, 2, 2), np.float64), np.empty((count, 2), np.float64), np.empty(count, np.float64)
        vertices = np.empty((2*count, 3), np.float64) if welded else np.empty(2*count, np.int64)
        out = Output(*(column.ctypes.data for column in (rows, ends, order, xy, w, chord, vertices)), count, 0, 0.)
        metrics['domain_input_prepare_seconds'] += perf_counter() - started
        token = request_cancel_address(cancel_address) if request_cancel_address is not None else cancel_address
        started = perf_counter()
        try:
            status = assemble(descriptors, len(descriptors), int(welded), ct.byref(out), token)
        finally:
            # The ABI receives raw pointers, including temporary dtype copies.
            retained_inputs.clear()
        metrics['domain_input_native_seconds'] += perf_counter() - started
        if status == 1:
            raise cancelled('Native boundary domain assembly cancelled')
        if status:
            return fallback(DECLINE.get(status, 'unknown_status'))
        checkpoint()
        if not 0 < out.vertex_count <= 2*count:
            raise RuntimeError('Native boundary domain assembly returned an invalid vertex count')
        policy = dict(control['policy'])
        policy['min_length_px'] *= pixel_scale
        names = VertexNames(vertices[:out.vertex_count], chunks[0].mesh, welded, metrics)
        metrics['domain_input_batches'] += 1
        metrics['domain_input_sources'] += count
        return boundary.DeviceDomain(name, rows, ends, names, order, xy, w, chord, out.chord_sum,
                                     control['max_gap_px'] * pixel_scale, policy)

    stack.enter_context(patch.object(boundary, 'numeric_domain', build))

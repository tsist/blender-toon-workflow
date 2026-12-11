# SPDX-License-Identifier: GPL-3.0-or-later
"""Bind the native Object coverage table packer in toon_outline_core.dll."""

import ctypes as ct

import numpy as np

from ..columns import CoverageCSR


class _Input(ct.Structure):
    _fields_ = [
        ('keys', ct.c_void_p),
        ('channels', ct.c_void_p),
        ('ranges', ct.c_void_p),
        ('reverse', ct.c_void_p),
        ('mesh_count', ct.c_int64),
        ('row_count', ct.c_int64),
    ]


class _Output(ct.Structure):
    _fields_ = [
        (name, ct.c_void_p)
        for name in ('ordered', 'group_edges', 'group_spans', 'edges', 'starts', 'spans')
    ] + [('ordered_count', ct.c_int64)]


def bind(dll):
    abi = dll.toon_object_interval_pack_abi
    abi.argtypes = []
    abi.restype = ct.c_uint32
    if abi() != 1:
        raise RuntimeError('Unexpected interval pack ABI')
    call = dll.toon_object_interval_pack
    call.argtypes = [ct.POINTER(_Input), ct.POINTER(_Output)]
    call.restype = ct.c_int

    def pack(mesh_count, keys, channels, spans, *, reverse=None):
        count = len(keys)
        if (
            not isinstance(mesh_count, (int, np.integer)) or mesh_count < 0
            or keys.shape != (count, 2) or channels.shape != (count,) or spans.shape != (count, 2)
            or keys.dtype != np.int64 or spans.dtype != np.float64
            or (reverse is not None and (
                reverse.shape != (count,) or reverse.dtype not in (np.bool_, np.uint8)
            ))
        ):
            raise ValueError('Invalid detached Object coverage column layout')
        if channels.dtype != np.uint8:
            if channels.dtype.kind not in 'ui' or np.any((channels < 0) | (channels >= 4)):
                raise ValueError('Invalid detached Object coverage channels')
        keys = np.require(keys, requirements=['C', 'A'])
        channels = np.require(channels, dtype=np.uint8, requirements=['C', 'A'])
        spans = np.require(spans, requirements=['C', 'A'])
        if reverse is not None:
            reverse = np.require(reverse, requirements=['C', 'A'])

        groups = 4 * int(mesh_count)
        ordered = np.empty((count, 2), np.int64)
        group_edges = np.empty(groups + 1, np.int64)
        group_spans = np.empty(groups + 1, np.int64)
        edges = np.empty(count, np.int64)
        starts = np.empty(count + groups, np.int64)
        packed = np.empty((count, 2), np.float64)
        outputs = (ordered, group_edges, group_spans, edges, starts, packed)
        out = _Output(*(array.ctypes.data for array in outputs), 0)
        request = _Input(keys.ctypes.data, channels.ctypes.data, spans.ctypes.data,
                         reverse.ctypes.data if reverse is not None else None, mesh_count, count)
        if call(ct.byref(request), ct.byref(out)) != 1:
            raise ValueError('Invalid detached Object coverage columns or interval budget exceeded')
        for array in outputs:
            array.flags.writeable = False

        columns = []
        for group in range(groups):
            first_edge, last_edge = group_edges[group:group + 2]
            first_span, last_span = group_spans[group:group + 2]
            columns.append(CoverageCSR(
                edges[first_edge:last_edge], starts[group + first_edge:group + last_edge + 1],
                packed[first_span:last_span],
            ))
        return ordered[:out.ordered_count], tuple(tuple(columns[i:i + 4]) for i in range(0, groups, 4))

    return pack

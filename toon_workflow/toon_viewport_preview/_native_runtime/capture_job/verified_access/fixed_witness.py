# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional owned witnesses for already detached capture columns."""

from dataclasses import dataclass
from functools import lru_cache
from sys import getsizeof, platform

import numpy as np


@dataclass(frozen=True, slots=True)
class _Snapshot:
    layout: tuple
    columns: tuple[bytes, ...]
    charged_bytes: int


def _columns(row, fixed_fields):
    for name in fixed_fields:
        yield ('mesh', name), getattr(row, name)
    for layer in row.layers:
        for name in ('linear_rgba', 'srgb_rgba'):
            yield ('color', layer['name'], layer['domain'], name), layer[name]
    for layer in row.uv_layers:
        yield ('uv', layer['name']), layer['uv']


def _layout(columns):
    description = []
    for name, array in columns:
        if (type(array) is not np.ndarray or not array.flags.c_contiguous
                or array.dtype.kind not in 'biuf' or any(type(part) is not str for part in name)):
            return None
        description.append((name, array.dtype.str, array.shape))
    return tuple(description)


def _charge(columns, description):
    # Include an allowance for the dict entry, both tuples, ndarray storage
    # length and Python headers. Values retained by the store are bytes only.
    return 512 + sum(array.nbytes + 512 + getsizeof(dtype) + sum(map(getsizeof, name))
                     + sum(map(getsizeof, shape))
                     for (_, array), (name, dtype, shape) in zip(columns, description, strict=True))


@lru_cache(maxsize=1)
def _system_compare():
    if platform != 'win32':
        return None
    import ctypes as ct

    try:
        runtime = ct.CDLL('ucrtbase.dll', winmode=0x800)
        compare = runtime.memcmp
    except (AttributeError, OSError):
        return None
    compare.argtypes = (ct.c_void_p, ct.c_char_p, ct.c_size_t)
    compare.restype = ct.c_int
    return compare


def _same_bytes(array, saved):
    if not saved:
        return True
    compare = _system_compare()
    if compare is not None:
        # `saved` can contain NULs. memcmp reads the explicit byte length and
        # this call keeps both original owners alive through its return.
        return compare(array.ctypes.data, saved, len(saved)) == 0
    actual = np.frombuffer(array, dtype=np.uint8)
    expected = np.frombuffer(saved, dtype=np.uint8)
    # Compare in native NumPy batches, bounding the temporary boolean buffer.
    block = 1024**2
    return all(np.array_equal(actual[i:i+block], expected[i:i+block]) for i in range(0, len(saved), block))


class FixedWitnessStore:
    """Own exact column copies when the capture session has explicit budget.

    The caller admits the RNA/graph schemas independently and only remembers
    a row after the existing full copied/borrowed proof. Serialize methods
    under that authority lock. Discard on certificate eviction or invalidation
    and clear at graph change, cancellation or owner teardown.
    """

    def __init__(self, *, fixed_fields, digest, byte_limit):
        if type(byte_limit) is not int or byte_limit < 0 or not callable(digest):
            raise ValueError('A byte limit and the existing summary function are required')
        self._fixed_fields = tuple(fixed_fields)
        self._digest = digest
        self.byte_limit = byte_limit
        self.retained_bytes = 0
        self.peak_bytes = 0
        self._entries = {}

    def discard(self, key):
        old = self._entries.pop(key, None)
        if isinstance(old, _Snapshot):
            self.retained_bytes -= old.charged_bytes

    def clear(self):
        self._entries.clear()
        self.retained_bytes = 0

    def remember(self, key, row):
        """Retain exact bytes if admitted, or retain the previous summary."""
        self.discard(key)
        if self.retained_bytes < self.byte_limit:
            columns = tuple(_columns(row, self._fixed_fields))
            layout = _layout(columns)
            if layout is not None:
                charged = _charge(columns, layout)
                if charged <= self.byte_limit-self.retained_bytes:
                    try:
                        blobs = tuple(array.tobytes(order='C') for _, array in columns)
                    except MemoryError:
                        pass
                    else:
                        self._entries[key] = _Snapshot(layout, blobs, charged)
                        self.retained_bytes += charged
                        self.peak_bytes = max(self.peak_bytes, self.retained_bytes)
                        return 'snapshot'
        self._entries[key] = self._digest(row)
        return 'digest'

    def matches(self, key, row):
        saved = self._entries.get(key)
        if saved is None:
            return False
        if not isinstance(saved, _Snapshot):
            return self._digest(row) == saved
        columns = tuple(_columns(row, self._fixed_fields))
        if _layout(columns) != saved.layout:
            return False
        return all(_same_bytes(array, blob) for (_, array), blob in zip(columns, saved.columns, strict=True))

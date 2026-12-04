# SPDX-License-Identifier: GPL-3.0-or-later
"""Conservative reuse of one completed width-independent viewport capture."""

from dataclasses import dataclass
from struct import pack

import numpy as np


_DERIVED_GEOMETRY = frozenset(('capture_seconds', 'meshes', 'visibility_bvh',
                               'intersection_sources', 'object_partition', 'object_parent_owner',
                               '_line_function_capture'))
# The phase snapshot, Object partition, triangle intersections and BVH have
# no UV input. Painting must still see every UV layer in the fresh capture.
_DERIVED_MESH = frozenset(('depth_batch', 'uv_layers'))
_COMPARE_BYTES = 64 * 1024


def _same_object_string(left, right):
    # The detached Mesh uses dtype=object for per-face material names. Never
    # compare arbitrary objects or accept equal pointer bytes from that table.
    kind = type(left)
    return (kind is str or kind is np.str_) and kind is type(right) and left == right


def _bytes_equal(left, right):
    left_bytes = left.view(np.uint8).reshape(-1)
    right_bytes = right.view(np.uint8).reshape(-1)
    for first in range(0, left_bytes.size, _COMPARE_BYTES):
        end = first + _COMPARE_BYTES
        if left_bytes[first:end].tobytes() != right_bytes[first:end].tobytes():
            return False
    return True


def _arrays_equal(left, right):
    if left.shape != right.shape or left.dtype != right.dtype or left.strides != right.strides:
        return False
    if left.dtype == np.dtype(object):
        if left.size and not any(left.strides):
            first = (0,) * left.ndim
            return _same_object_string(left[first], right[first])
        return all(_same_object_string(a, b) for a, b in zip(left.flat, right.flat))
    if left.dtype.hasobject or not 0 < left.itemsize <= _COMPARE_BYTES:
        return False
    if left.flags.c_contiguous or left.flags.f_contiguous:
        # K-order flattening is a view for these layouts, whose strides agree.
        return _bytes_equal(left.ravel(order='K'), right.ravel(order='K'))
    if left.size and not any(left.strides):
        first = (slice(0, 1),) * left.ndim
        return _bytes_equal(left[first].ravel(order='K'), right[first].ravel(order='K'))
    # Strided arrays stay bounded too. Forcing contiguous runs lets the byte
    # comparison see the original stored bits, including signed zero and NaNs.
    with np.nditer((left, right), flags=('external_loop','buffered','zerosize_ok'),
                   op_flags=(('readonly','contig'), ('readonly','contig')), order='C',
                   buffersize=_COMPARE_BYTES // left.itemsize) as chunks:
        return all(_bytes_equal(a, b) for a, b in chunks)


def _equal(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, np.ndarray):
        return _arrays_equal(left, right)
    if isinstance(left, dict):
        return tuple(left) == tuple(right) and all(_equal(left[key], right[key]) for key in left)
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, np.generic):
        return (left.dtype == right.dtype and not left.dtype.hasobject and left.dtype.itemsize <= _COMPARE_BYTES
                and left.tobytes() == right.tobytes())
    if type(left) is float:
        return pack('=d', left) == pack('=d', right)
    return (left is None or type(left) in (bool, int, str, bytes)) and left == right


def _fields(value, excluded):
    return {key: field for key, field in vars(value).items() if key not in excluded}


def equal_capture_steps(previous, fresh):
    """Compare the detached inputs consumed by the reusable geometry stages."""
    if (type(previous) is not type(fresh) or len(previous.meshes) != len(fresh.meshes)
            or not _equal(_fields(previous, _DERIVED_GEOMETRY), _fields(fresh, _DERIVED_GEOMETRY))):
        return False
    for count, (before, after) in enumerate(zip(previous.meshes, fresh.meshes), 1):
        if type(before) is not type(after) or not _equal(_fields(before, _DERIVED_MESH), _fields(after, _DERIVED_MESH)):
            return False
        yield dict(stage='width-capture-compare', meshes_done=count, meshes_total=len(fresh.meshes))
    return True


def carry_spatial_results(previous, fresh):
    """Install only completed spatial products onto the new painting inputs."""
    for name in ('object_partition', 'intersection_sources', 'visibility_bvh'):
        if hasattr(previous, name):
            setattr(fresh, name, getattr(previous, name))


@dataclass(frozen=True, slots=True)
class Completed:
    key: tuple
    width: float
    plan: object
    geometry: object
    phase: object

    def can_reuse(self, key, width, plan):
        return key is not None and self.key == key and self.width != width and self.plan is plan

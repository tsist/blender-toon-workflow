# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact authority check between two immutable, detached mesh captures."""

import numpy as np


_CHUNK = 256 * 1024
_COLUMNS = (
    ('local', 3, 'f'), ('world', 4, 'f'), ('normals', 3, 'f'), ('centers', 3, 'f'),
    ('edges', 2, 'iu'), ('loop_edges', None, 'iu'), ('loop_vertex', None, 'iu'),
    ('starts', None, 'iu'), ('totals', None, 'iu'), ('triangles', 3, 'iu'),
    ('triangle_loops', 3, 'iu'), ('triangle_polygons', None, 'iu'), ('marks', None, 'b'),
    ('materials', None, 'i'), ('sharp', None, 'b'), ('smooth', None, 'b'),
)


def _instance_equal(left, right):
    kind = type(left)
    if kind is not type(right):
        return False
    if kind is tuple:
        return len(left) == len(right) and all(_instance_equal(a, b) for a, b in zip(left, right))
    return kind in (int, bool, str, type(None)) and left == right


def _chunk_equal(left, right):
    if left.dtype.kind == 'f' and not np.isfinite(left).all():
        return False
    return np.array_equal(left.view(np.uint8), right.view(np.uint8))


def _array_equal(left, right, shape, kinds):
    if (type(left) is not np.ndarray or type(right) is not np.ndarray
            or left.shape != shape or right.shape != shape or left.dtype != right.dtype
            or left.strides != right.strides or left.dtype.kind not in kinds
            or left.dtype.metadata is not None or right.dtype.metadata is not None or not left.dtype.isnative
            or not 0 < left.dtype.itemsize <= _CHUNK):
        return False
    if left.size == 0:
        return True
    size = _CHUNK // left.dtype.itemsize
    if left.flags.c_contiguous or left.flags.f_contiguous:
        a, b = left.ravel(order='K'), right.ravel(order='K')
        return all(_chunk_equal(a[start:start + size], b[start:start + size])
                   for start in range(0, a.size, size))
    with np.nditer((left, right), flags=('external_loop', 'buffered'),
                   op_flags=(('readonly', 'contig'), ('readonly', 'contig')),
                   order='C', buffersize=size) as chunks:
        return all(_chunk_equal(a, b) for a, b in chunks)


def _columns_equal(left, right):
    sizes = dict(local=len(left.local), normals=len(left.starts), centers=len(left.starts), edges=len(left.edges),
                 loop_edges=len(left.loop_vertex), loop_vertex=len(left.loop_vertex), starts=len(left.starts),
                 totals=len(left.starts), triangles=len(left.triangles), triangle_loops=len(left.triangles),
                 triangle_polygons=len(left.triangles), marks=len(left.edges), materials=len(left.starts),
                 sharp=len(left.edges), smooth=len(left.starts), world=4)
    if left.world.dtype != np.dtype(np.float64) or left.materials.dtype != np.dtype(np.int32):
        return False
    return all(_array_equal(getattr(left, key), getattr(right, key),
                            (sizes[key],) if width is None else (sizes[key], width), kinds)
               for key, width, kinds in _COLUMNS)


def _same_layer_list(left, right):
    return type(left) in (tuple, list) and type(left) is type(right) and len(left) == len(right)


def _layers_equal(left, right):
    if not _same_layer_list(left.colors, right.colors) or not _same_layer_list(left.uvs, right.uvs):
        return False
    domain_sizes = {'POINT': len(left.local), 'CORNER': len(left.loop_vertex)}
    for a, b in zip(left.colors, right.colors):
        if (type(a) is not tuple or type(b) is not tuple or len(a) != 5 or len(b) != 5
                or any(type(value) is not str for value in (*a[:3], *b[:3])) or a[:3] != b[:3]):
            return False
        _, domain, data_type, linear, srgb = a
        if domain not in domain_sizes or data_type not in ('FLOAT_COLOR', 'BYTE_COLOR'):
            return False
        shape = (domain_sizes[domain], 4)
        if not _array_equal(linear, b[3], shape, 'f'):
            return False
        if data_type == 'BYTE_COLOR':
            if not _array_equal(srgb, b[4], shape, 'f'):
                return False
        elif srgb is not None or b[4] is not None:
            return False
    for a, b in zip(left.uvs, right.uvs):
        if (type(a) is not tuple or type(b) is not tuple or len(a) != 2 or len(b) != 2
                or type(a[0]) is not str or type(b[0]) is not str or a[0] != b[0]
                or not _array_equal(a[1], b[1], (len(left.loop_vertex), 2), 'f')):
            return False
    return True


def equal(left, right):
    """Accept only matching raw inputs; the caller owns capture and publication.

    An unsupported value declines reuse. The ordinary mesh build remains
    responsible for topology and shading validation and its original errors.
    """
    if type(left) is not type(right):
        return False
    try:
        return (type(left.name) is str and type(right.name) is str and left.name == right.name
                and type(left.pointer) is int and type(right.pointer) is int and left.pointer == right.pointer
                and (left.instance_key is None or type(left.instance_key) is tuple)
                and _instance_equal(left.instance_key, right.instance_key)
                and _columns_equal(left, right) and _layers_equal(left, right))
    except (AttributeError, ReferenceError, TypeError, ValueError, OverflowError, FloatingPointError, RecursionError):
        return False

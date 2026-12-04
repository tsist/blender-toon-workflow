# SPDX-License-Identifier: GPL-3.0-or-later
"""Pack detached geometry and identify intersection endpoints by their support vertices."""
from time import perf_counter

import numpy as np


def pack_steps(meshes, *, cooperative):
    meshes = tuple(meshes)
    count = sum(len(mesh.triangles) for mesh in meshes)
    triangles = np.empty((count, 3, 3), np.float64)
    references = np.empty((count, 2), np.int_ if meshes else np.int64)
    vertex_dtype = np.result_type(*(m.triangles.dtype for m in meshes)) if meshes else np.int64
    vertices = np.empty((count, 3), vertex_dtype)
    tags = np.empty(count, np.int64)
    bounds = np.empty((count, 6), np.float64)
    start = vertex_offset = 0
    tick = perf_counter()
    seconds = 0.
    for index, mesh in enumerate(meshes):
        for first in range(0, len(mesh.triangles), 32768):
            last = min(first + 32768, len(mesh.triangles))
            block = slice(start + first, start + last)
            ids = mesh.triangles[first:last]
            xyz = triangles[block]
            xyz[:] = mesh.vertices[ids]
            lo, hi = bounds[block, :3], bounds[block, 3:]
            np.minimum(xyz[:,0], xyz[:,1], out=lo)
            np.minimum(lo, xyz[:,2], out=lo)
            np.maximum(xyz[:,0], xyz[:,1], out=hi)
            np.maximum(hi, xyz[:,2], out=hi)
            local = np.arange(first, last, dtype=np.int_)
            references[block, 0] = index
            references[block, 1] = local
            vertices[block] = ids + vertex_offset
            tags[block] = local + mesh.face_offset
            if cooperative:
                seconds += perf_counter() - tick
                yield dict(phase='intersection_input', triangles_done=start + last, candidates=0, segments=0)
                tick = perf_counter()
        start += len(mesh.triangles)
        vertex_offset += len(mesh.vertices)
    return triangles, references, vertices, tags, bounds, seconds + perf_counter() - tick


def endpoint_indices(vertices, pairs, masks):
    """Rank two unordered support features by the original nested tuple ordering."""
    if not len(pairs):
        return np.empty((0, 2), np.int64), 0
    # Dense ranks preserve integer ordering, including negative source indices.
    # Each selected feature is a sorted tuple of zero to three vertex IDs.
    # A trailing -1 orders a strict prefix before its longer counterpart.
    distinct, ranks = np.unique(vertices[pairs], return_inverse=True)
    ranks = ranks.reshape(len(pairs), 1, 2, 3)
    selected = (masks[:,:,:,None] & np.array([1, 2, 4], np.uint8)) != 0
    features = np.where(selected, ranks, len(distinct))
    features.sort(axis=-1)
    features[features == len(distinct)] = -1
    features = features.reshape(-1, 2, 3)
    a, b = features[:,0], features[:,1]
    swap = (a[:,0] > b[:,0]) | ((a[:,0] == b[:,0]) & (
        (a[:,1] > b[:,1]) | ((a[:,1] == b[:,1]) & (a[:,2] > b[:,2]))))
    features[swap] = features[swap, ::-1]
    keys = features.reshape(-1, 6)
    order = np.lexsort(keys.T[::-1])
    ordered = keys[order]
    different = np.any(ordered[1:] != ordered[:-1], axis=1)
    ids = np.empty(len(order), np.int64)
    ids[order[0]] = 0
    ids[order[1:]] = np.cumsum(different, dtype=np.int64)
    return ids.reshape(-1, 2), int(np.count_nonzero(different)) + 1

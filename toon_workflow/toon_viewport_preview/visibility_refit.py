# SPDX-License-Identifier: GPL-3.0-or-later
"""Reuse a median tree layout across RENDER poses. All triangle data is current."""
import numpy as np


def _area_cost(nodes, leaves):
    # Use the usual surface-area estimate with primitive counts in leaves.
    extent = nodes[:, 1, :3].astype(np.float64) - nodes[:, 0, :3]
    x, y, z = extent.T
    areas = x * y + y * z + z * x
    if not len(areas) or not 0 < areas[0] < np.inf:
        return np.inf
    return (areas.sum() + areas[leaves] @ (-nodes[leaves, 1, 3] - 1)) / areas[0]


def _layout_key(meshes, leaf_size):
    return leaf_size, tuple((mesh.instance_key, mesh.face_offset, len(mesh.triangles)) for mesh in meshes)


class RefitCache:
    """Store one triangle permutation and tree links. Own no geometry or GPU resources."""

    def __init__(self, max_bytes=16 * 1024 * 1024):
        self.max_bytes = max_bytes
        self.clear()

    def clear(self):
        self.entry = None
        self.stored_bytes = 0

    def remember(self, key, order, nodes):
        self.clear()
        # One scatter index per triangle; two links and at most two layout
        # indices per node. No positions or render results enter the budget.
        if order.nbytes + len(nodes) * 16 > self.max_bytes:
            return
        links = nodes[:, :, 3].astype(np.int32)
        leaf_mask = links[:, 1] < 0
        leaves = np.flatnonzero(leaf_mask).astype(np.int32)
        leaves = leaves[np.argsort(links[leaves, 0])]
        cost = _area_cost(nodes, leaves)
        if not np.isfinite(cost):
            return
        row = np.array([0], np.int32)
        levels = []
        while len(row):
            parents = row[~leaf_mask[row]]
            if not len(parents):
                break
            levels.append(parents)
            row = links[parents].reshape(-1)
        scatter = np.empty(order.shape, np.int32)
        scatter[order] = np.arange(len(order), dtype=np.int32)
        self.stored_bytes = scatter.nbytes + links.nbytes + leaves.nbytes + sum(a.nbytes for a in levels)
        self.entry = key, scatter, links, leaves, levels, cost

    def build_steps(self, meshes, leaf_size, build_median):
        key = _layout_key(meshes, leaf_size)
        if self.entry is not None and self.entry[0] == key:
            tables = yield from self._refit_steps(meshes, self.entry)
            if tables is not None:
                return tables
        # Publish the replacement plan only once a full build has finished.
        return (yield from build_median(meshes, leaf_size, lambda order, nodes: self.remember(key, order, nodes)))

    def _refit_steps(self, meshes, entry):
        _, scatter, links, leaves, levels, original_cost = entry
        nodes = np.empty((len(links), 2, 4), np.float32)
        nodes[:, :, 3] = links
        packed = np.ones((len(scatter), 3, 4), np.float32)
        offset = 0
        for mi, mesh in enumerate(meshes):
            for first in range(0, len(mesh.triangles), 65536):
                end = min(first + 65536, len(mesh.triangles))
                rows = scatter[offset + first:offset + end]
                packed[rows, :, :3] = mesh.vertices[mesh.triangles[first:end]]
                packed[rows, 0, 3] = np.arange(first, end, dtype=np.int32) + mesh.face_offset
                yield dict(stage='visibility-refit-input', mesh=mi, triangles=end)
            offset += len(mesh.triangles)
        xyz = packed[:, :, :3]
        starts = links[leaves, 0]
        for side, reduce in enumerate((np.minimum, np.maximum)):
            extrema = reduce(reduce(xyz[:, 0], xyz[:, 1]), xyz[:, 2])
            nodes[leaves, side, :3] = reduce.reduceat(extrema, starts, axis=0)
        for parents in reversed(levels):
            a, b = links[parents].T
            nodes[parents, 0, :3] = np.minimum(nodes[a, 0, :3], nodes[b, 0, :3])
            nodes[parents, 1, :3] = np.maximum(nodes[a, 1, :3], nodes[b, 1, :3])
        cost = _area_cost(nodes, leaves)
        if not np.isfinite(cost) or cost > 1.35 * original_cost:
            yield dict(stage='visibility-refit-rebuild')
            return None
        yield dict(stage='visibility-refit', nodes=len(nodes), surface_cost_ratio=float(cost / original_cost))
        return nodes.reshape(-1, 4), packed.reshape(-1, 4)

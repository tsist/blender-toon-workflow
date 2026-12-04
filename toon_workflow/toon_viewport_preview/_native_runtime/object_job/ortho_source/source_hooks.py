# SPDX-License-Identifier: GPL-3.0-or-later
"""Feed captured orthographic sources to the existing native frame job."""

from time import perf_counter
from unittest.mock import patch

import numpy as np

from ...object_job.bulk_job.coverage.coverage_hooks import _MappedRow
from ...object_job.source_stream.stream_hooks import _Block, _Row, _Rows


class _OrthographicBlock(_Block):
    __slots__ = ()


def _collect(objects, camera, include_open, captured, parent_rows, geometry, columns_type, reduce, checkpoint):
    if len(objects) != len(captured) or (parent_rows is not None and len(parent_rows) != len(objects)):
        return None
    cp = geometry._camera_parameters(camera)
    toward, epsilon = cp['toward_camera'], geometry._NUMERIC_EPS
    screen_scale = np.array([cp['width']/2, cp['height']/2])
    blocks, masks = [], []
    report = dict(object_count=len(objects), candidate_edges=0, projected_edges=0, near_far_rejected=0,
                  near_far_clipped=0, screen_border_clipping='deferred; complete offscreen extent retained',
                  normal_domain='actual input triangle geometric winding normals',
                  tangent_policy='non-front; explicitly counted', objects=[])

    for index, (obj, mapping) in enumerate(zip(objects, captured, strict=True)):
        if checkpoint is not None:
            checkpoint()
        topology = obj.get('_triangle_topology')
        if not obj.get('_object_owned_geometry') or topology is None or any(obj['material_culling']):
            return None
        arrays, vertices = obj['arrays'], obj['world_vertices']
        edges = np.asarray(arrays['edges'])
        ne, nv = len(edges), len(vertices)
        keys, counts, valid = (topology[key] for key in ('keys', 'counts', 'valid'))
        frozen = None if parent_rows is None else parent_rows[index]
        facing = topology['normals'] @ toward if frozen is None else frozen[1]
        support = reduce(topology, facing, epsilon, checkpoint)
        if support is None:
            return None
        front, positive, negative, tangent, degenerate = support
        valid_count = counts-degenerate
        silhouette = (front > 0) & (valid_count > front)
        opened = (counts == 1) & (valid_count == 1)
        mapping_ranks = geometry._rank_edges(mapping, nv, keys) if frozen is None else frozen[2]
        edge_keys, ranks, present = mapping_ranks
        masks.append(geometry._parent_masks(ranks, present, silhouette, opened))

        original_keys, ranks, present = edge_keys[:ne], ranks[:ne], present[:ne]
        candidates = silhouette | opened if include_open else silhouette
        both = (positive > 0) & (negative > 0)
        selected = np.zeros(ne, np.bool_)
        selected[present] = candidates[ranks[present]]
        original_ids = np.flatnonzero(selected)
        represented = np.zeros(len(keys), np.bool_)
        represented[ranks[present]] = True
        virtual = np.flatnonzero(candidates & ~represented)
        duplicate_ids = topology.get('cached_duplicate_original_edge_ids') if frozen is not None else None
        if duplicate_ids is None:
            _, inverse, multiplicity = np.unique(original_keys, return_inverse=True, return_counts=True)
            duplicate_ids = np.flatnonzero(multiplicity[inverse] > 1)
        nonmanifold = keys[counts > 2]
        nonmanifold_original = (np.flatnonzero(present & (counts[np.minimum(ranks, len(keys)-1)] > 2))
                                if len(keys) else np.empty(0, np.int64))
        polygon_counts = np.bincount(np.asarray(arrays['loop_edge']), minlength=ne)
        polygon_normals = obj['world_face_normals']
        polygon_facing = polygon_normals @ toward
        polygon_valid = np.linalg.norm(polygon_normals, axis=1) > 0
        count = len(original_ids)+len(virtual)
        report['objects'].append(dict(obj['_geometry_diagnostics'], object_id=obj['id'], edge_count=ne,
            triangle_edge_count=len(keys), candidate_count=count, silhouette_count=int(silhouette.sum()),
            open_count=int(opened.sum()) if include_open else 0, original_edge_candidate_count=len(original_ids),
            internal_diagonal_candidate_count=len(virtual),
            local_both_side_candidate_count=int(both[ranks[original_ids]].sum()+both[virtual].sum()),
            local_surface_domain_method='culling-aware incident triangle projected side; no candidate removal',
            loose_edge_ids=np.flatnonzero(polygon_counts == 0).tolist(),
            nonmanifold_edge_ids=nonmanifold_original.tolist(),
            nonmanifold_triangle_edge_vertex_ids=np.column_stack((nonmanifold//nv, nonmanifold%nv)).tolist(),
            duplicate_original_edge_ids=duplicate_ids.tolist(), zero_area_triangle_ids=topology['zero_area_triangle_ids'],
            tangent_triangle_ids=np.flatnonzero(valid & (np.abs(facing) <= epsilon)).tolist(),
            tangent_face_ids=np.flatnonzero(polygon_valid & (np.abs(polygon_facing) <= epsilon)).tolist(),
            tangent_face_ids_scope='preserved polygon-normal diagnostic only; not used for classification',
            culled_open_edge_ids=[]))
        report['candidate_edges'] += count
        if not count:
            continue

        pairs = np.concatenate((edges[original_ids], np.column_stack((keys[virtual]//nv, keys[virtual]%nv))))
        ranked = np.concatenate((ranks[original_ids], virtual))
        ids = np.concatenate((original_ids, np.full(len(virtual), -1, np.int64)))
        # Retain the same 2x4 chord transform as the frozen path. Clip in signed
        # view depth before projecting, even when the near plane is behind zero.
        ends = vertices[pairs]
        depth = -geometry._chord_transform(ends, cp['view'])[:, :, 2]
        window, alive = geometry._depth_intervals(depth, cp['near'], cp['far'])
        window, depth = window[alive], depth[alive]
        if np.any(window[:, 0] == window[:, 1]):
            # The two stock category APIs handle point-only sources differently.
            return None
        report['near_far_rejected'] += count-len(window)
        report['near_far_clipped'] += int(np.count_nonzero((window[:, 0] != 0) | (window[:, 1] != 1)))
        if not len(window):
            continue
        world = geometry._chord_points(ends[alive], window)
        clip = geometry._chord_transform(world, cp['view_projection'])
        geometry._require(bool((np.abs(clip[:, :, 3]) > epsilon).all()), 'Projection has zero homogeneous w')
        xy = (clip[:, :, :2]/clip[:, :, 3:4]+1)*screen_scale
        depth = depth[:, 0, None]+window*(depth[:, 1]-depth[:, 0])[:, None]
        columns = columns_type(world, xy, depth, interval=window, clip_w=np.ones_like(window))
        if not columns.geometry_is_certified():
            return None

        pair = np.ascontiguousarray(pairs[alive], np.int64)
        rank = ranked[alive]
        forward = pair[:, 0] <= pair[:, 1]
        a, b = positive[rank], negative[rank]
        side = np.column_stack((np.where(forward, a, b), np.where(forward, b, a), tangent[rank],
                                np.zeros(len(pair), np.int64), degenerate[rank], counts[rank]))
        blocks.append(_OrthographicBlock(obj['id'], pair, ids[alive], silhouette[rank], both[rank], side, columns))
        report['projected_edges'] += len(pair)
    return _Rows(blocks), report, masks


def install(pencil, stack, metrics):
    """Install after source_stream; the native frame ABI and perspective path are shared."""
    adapter = pencil('object_adapter')
    geometry = pencil('_object_core.geometry')
    source_records = pencil('_object_core.source_records')
    reduce_incidence = pencil('_object_core.source_support').reduce_incidence
    previous, previous_legacy = adapter.classify_project, _Row.legacy
    metrics.update(ortho_source_frames=0, ortho_source_rows=0, ortho_source_seconds=0., ortho_source_fallbacks=0)

    def project(objects, camera, include_open=True, *, checkpoint=None, _compact_sources=False,
                _captured_edges=None, _parent_rows=None):
        if camera.get('clip_depth_policy') == 'signed_ortho_view' and _compact_sources and _captured_edges is not None:
            started = perf_counter()
            result = _collect(objects, camera, include_open, _captured_edges, _parent_rows, geometry,
                              source_records._SourceColumns, reduce_incidence, checkpoint)
            metrics['ortho_source_seconds'] += perf_counter()-started
            if result is not None:
                metrics['ortho_source_frames'] += 1
                metrics['ortho_source_rows'] += len(result[0])
                return result
            metrics['ortho_source_fallbacks'] += 1
        return previous(objects, camera, include_open, checkpoint=checkpoint, _compact_sources=_compact_sources,
                        _captured_edges=_captured_edges, _parent_rows=_parent_rows)

    def parameter(row, column):
        if isinstance(row.block, _OrthographicBlock):
            return float(row.block.columns.interval[row.index, column])
        return float(column)

    def legacy(row, packed):
        if isinstance(row.block, _OrthographicBlock):
            return packed(row.object_id, row.edge_id, row.original_edge_id, row.vertex_ids, row.kind,
                          row.local_surface_domain_both_sides, tuple(map(int, row.block.support[row.index])),
                          row.u0, row.u1, row.block.columns, row.index)
        return previous_legacy(row, packed)

    stack.enter_context(patch.object(adapter, 'classify_project', project))
    stack.enter_context(patch.object(_Row, 'u0', property(lambda row: parameter(row, 0))))
    stack.enter_context(patch.object(_Row, 'u1', property(lambda row: parameter(row, 1))))
    # The native job returns captured u values. Only unresolved rows still need
    # the clipped endpoint window when the Python category kernel sees them.
    stack.enter_context(patch.object(_MappedRow, 'u0', 0.))
    stack.enter_context(patch.object(_MappedRow, 'u1', 1.))
    stack.enter_context(patch.object(_Row, 'legacy', legacy))

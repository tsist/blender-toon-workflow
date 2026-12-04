# SPDX-License-Identifier: GPL-3.0-or-later
"""Detach the raw Blender RNA columns used to build a RENDER Mesh row."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np


@dataclass(frozen=True, slots=True)
class Raw:
    local: np.ndarray
    world: np.ndarray
    normals: np.ndarray
    centers: np.ndarray
    edges: np.ndarray
    loop_edges: np.ndarray
    loop_vertex: np.ndarray
    starts: np.ndarray
    totals: np.ndarray
    triangles: np.ndarray
    triangle_loops: np.ndarray
    triangle_polygons: np.ndarray
    marks: np.ndarray
    materials: np.ndarray
    colors: tuple[tuple[str, str, str, np.ndarray, np.ndarray | None], ...]
    uvs: tuple[tuple[str, np.ndarray], ...]
    sharp: np.ndarray
    smooth: np.ndarray
    name: str
    pointer: int
    instance_key: tuple | None


def _record(audit, key, elapsed):
    audit[key] = audit.get(key, 0.) + elapsed


def read(geometry, obj, graph, options, *, borrowed, positions, triangles, audit=None):
    """Read the evaluated Mesh inside the caller's synchronous capture scope.

    The authority decides whether borrowing is permitted. The returned row
    contains Python values and caller-owned arrays. A copied Mesh is cleared
    even when a column reader raises.
    """
    started = perf_counter() if audit is not None else 0.
    evaluated = obj.evaluated_get(graph)
    native = geometry._use_native_attributes(graph)
    mesh = evaluated.data if borrowed else evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
    acquired = perf_counter() if audit is not None else 0.

    try:
        array, scalar = geometry._array, geometry._scalar_array
        mesh.calc_loop_triangles()
        local = positions(mesh, native, graph)
        matrix_world = options.get('matrix_world')
        world = np.array(evaluated.matrix_world if matrix_world is None else matrix_world,
                         dtype=np.float64, order='C', copy=True)
        triangle_loops = array(mesh.loop_triangles, 'loops', 3, np.int32)
        edges = array(mesh.edges, 'vertices', 2, np.int32)
        name = options.get('source_name')
        name = obj.name if name is None else name
        pointer = obj.as_pointer()
        instance_key = options.get('instance_key')
        instance_key = None if instance_key is None else tuple(instance_key)

        normals = array(mesh.polygons, 'normal', 3, np.float32)
        centers = array(mesh.polygons, 'center', 3, np.float32)
        loop_edges = scalar(mesh, mesh.loops, 'edge_index', np.int32, native)
        loop_vertex = scalar(mesh, mesh.loops, 'vertex_index', np.int32, native)
        starts = array(mesh.polygons, 'loop_start', 1, np.int32)
        totals = array(mesh.polygons, 'loop_total', 1, np.int32)
        triangle_vertices, triangle_polygons = triangles(
            mesh, loop_vertex, triangle_loops, starts, totals, len(local), native, graph)

        mark = mesh.attributes.get('freestyle_edge')
        if mark is None:
            marks = np.zeros(len(edges), dtype=np.bool_)
        else:
            if mark.domain != 'EDGE' or mark.data_type != 'BOOLEAN':
                raise ValueError('freestyle_edge requires a BOOLEAN EDGE attribute')
            marks = array(mark.data, 'value', 1, np.bool_)
        materials = scalar(mesh, mesh.polygons, 'material_index', np.int32, native)

        colors = []
        for attribute in mesh.color_attributes:
            linear = array(attribute.data, 'color', 4, np.float32)
            srgb = None
            if attribute.data_type == 'BYTE_COLOR':
                srgb = array(attribute.data, 'color_srgb', 4, np.float32)
                # Preserve the pinned Mesh's authoritative linear alpha.
                srgb[:, 3] = linear[:, 3]
            colors.append((attribute.name, attribute.domain, attribute.data_type, linear, srgb))
        uvs = tuple((layer.name, geometry._uv_array(mesh, layer, native)) for layer in mesh.uv_layers)
        sharp = scalar(mesh, mesh.edges, 'use_edge_sharp', np.bool_, native)
        smooth = scalar(mesh, mesh.polygons, 'use_smooth', np.bool_, native)

        return Raw(
            local=local, world=world, normals=normals, centers=centers,
            edges=edges, loop_edges=loop_edges, loop_vertex=loop_vertex,
            starts=starts, totals=totals, triangles=triangle_vertices,
            triangle_loops=triangle_loops, triangle_polygons=triangle_polygons,
            marks=marks, materials=materials, colors=tuple(colors), uvs=uvs,
            sharp=sharp, smooth=smooth, name=name, pointer=pointer, instance_key=instance_key,
        )
    finally:
        releasing = perf_counter() if audit is not None else 0.
        try:
            if not borrowed:
                evaluated.to_mesh_clear()
        finally:
            if audit is not None:
                released = perf_counter()
                _record(audit, 'capture_raw_acquire_seconds', acquired - started)
                _record(audit, 'capture_raw_read_seconds', releasing - acquired)
                _record(audit, 'capture_raw_release_seconds', released - releasing)

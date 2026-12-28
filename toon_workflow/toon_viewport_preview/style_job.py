# SPDX-License-Identifier: GPL-3.0-or-later
"""Latest-view CPU styling with a detached Blender-free input frame."""

from contextlib import closing
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from .geometry import Mesh
from .material_arrays import _CapturedPhasePalette
from .style import PreparedLayers
from .strokes import build_layers_steps
from .resident_parent.owner import owner_for


_MESH_FIELDS = (
    'name', 'instance_key', 'holdout', 'face_offset', 'merge_domain',
    'vertices', 'edges', 'triangles', 'normals', 'centers',
    'triangle_normals', 'triangle_centers', 'triangle_supports', 'triangle_edge_count', 'extra_triangles',
    'triangle_polygons', 'triangle_loops', 'face_start', 'loop_vertex', 'loop_edge', 'face_material',
    'original_edge_count', 'corners0', 'corners1', 'counts', 'faces0', 'faces1', 'virtual_edges',
    'smoothing', 'explicit_sharp', 'marks', 'material_boundary', 'normal_dot', 'face_material_names',
    'layers', 'uv_layers', 'selector_meta', '_phase_face_palette',
)


@dataclass(frozen=True, slots=True)
class _Group:
    name: str
    enabled: bool
    width_scale: float
    opacity: float
    line_set_id: int
    elements_only: bool


@dataclass(frozen=True, slots=True)
class _Settings:
    visibility: str
    opacity: float
    width_multiplier: float
    intersection_enabled: bool
    groups: tuple


@dataclass(frozen=True, slots=True)
class _Frame:
    geometry: SimpleNamespace
    plan: dict
    view: np.ndarray
    projection: np.ndarray
    perspective: bool
    width: int
    height: int
    scale: float
    settings: _Settings
    include_provenance: bool
    chain_phase: dict | None
    map_amounts: dict | None
    dash_patterns: dict | None
    compact_brush_records: bool = False
    compact_source_alpha: bool = False
    paint_preparation: object | None = None


def _captured_value(value):
    """Copy metadata and retain read-only views of detached capture buffers."""
    if type(value) is _CapturedPhasePalette:
        return value  # Lexical material and code arrays belong to this captured mesh.
    if type(value) is np.ndarray:
        view = value.view()
        view.flags.writeable = False
        return view
    if type(value) is dict:
        return {key: _captured_value(item) for key, item in value.items()}
    if type(value) is list:
        return [_captured_value(item) for item in value]
    if type(value) is tuple:
        return tuple(_captured_value(item) for item in value)
    if type(value) is PreparedLayers:
        # These arrays were validated by the owning capture. Preserve that
        # contract without rescanning full mesh attribute buffers here.
        return tuple.__new__(PreparedLayers, (_captured_value(row) for row in value))
    if value is None or type(value) in (str, bytes, bool, int, float) or isinstance(value, np.generic):
        return value
    raise TypeError('Unsupported detached style capture field: ' + type(value).__name__)


def _mesh_snapshot(mesh):
    # Only the already evaluated record and its pure NumPy methods cross the
    # boundary. Mesh.__init__ and its RNA inputs stay on the owning thread.
    row = Mesh.__new__(Mesh)
    # Only this detached, immutable geometry owns view-dependent results.
    # No entries or camera keys are copied back to the original capture.
    row._view_inputs = {}
    source = vars(mesh)
    row.__dict__.update({field: _captured_value(source[field]) for field in _MESH_FIELDS if field in source})
    return row


def _frame_snapshot(geometry, plan, view, projection, perspective, width, height, scale, settings,
                    include_provenance, chain_phase, map_amounts, dash_patterns, compact_brush_records=False,
                    compact_source_alpha=False):
    groups = tuple(_Group(str(row.name), bool(row.enabled), float(row.width_scale), float(row.opacity),
                          int(getattr(row, 'line_set_id', 1)), bool(getattr(row, 'elements_only', False)))
                   for row in settings.groups)
    controls = _Settings(str(settings.visibility), float(settings.opacity), float(settings.width_multiplier),
                         bool(getattr(settings, 'intersection_enabled', True)), groups)
    capture = SimpleNamespace(meshes=tuple(_mesh_snapshot(mesh) for mesh in geometry.meshes),
                              reference_points=_captured_value(getattr(geometry, 'reference_points', {})))
    # Transfer only the detachable owner, never any RNA/viewport context.
    capture.object_parent_owner = owner_for(geometry)
    # Those two caches and chain_phase are completed, detached data products.
    # View revisions replace them instead of editing their nested arrays.
    for key in ('intersection_sources', 'object_partition'):
        if hasattr(geometry, key):
            setattr(capture, key, getattr(geometry, key))
    # A compiled plan belongs to its revision. The pipeline constructs new
    # dictionaries for hierarchy/brush changes and leaves the author plan intact.
    return _Frame(capture, plan, np.array(view, copy=True),
                  np.array(projection, copy=True), bool(perspective),
                  int(width), int(height), float(scale), controls, bool(include_provenance),
                  chain_phase, _captured_value(map_amounts), _captured_value(dash_patterns), bool(compact_brush_records),
                  bool(compact_source_alpha))


def compute_style(frame, checkpoint):
    """Run the stroke builder without RNA or the Blender GPU context."""
    steps = build_layers_steps(
        frame.geometry, frame.plan, frame.view, frame.projection, frame.perspective,
        frame.width, frame.height, frame.scale, frame.settings,
        allow_intersection_capture=False, include_provenance=frame.include_provenance,
        chain_phase=frame.chain_phase, map_amounts=frame.map_amounts,
        dash_patterns=frame.dash_patterns, checkpoint=checkpoint,
        compact_brush_records=frame.compact_brush_records, compact_source_alpha=frame.compact_source_alpha,
        _paint=frame.paint_preparation)
    with closing(steps):
        while True:
            checkpoint()
            try:
                next(steps)
            except StopIteration as done:
                checkpoint()
                return done.value, getattr(frame.geometry, 'object_partition', None)


def build_layers_async_steps(geometry, plan, view, projection, perspective, width, height, scale, settings, *,
                             allow_intersection_capture=False, include_provenance=False, chain_phase=None,
                             map_amounts=None, dash_patterns=None, scheduler, owner, compact_brush_records=False,
                             compact_source_alpha=False):
    """Capture owning-thread settings, then yield until the latest style job finishes."""
    if allow_intersection_capture:
        raise ValueError('Asynchronous style requires owning-thread intersection capture')
    frame = _frame_snapshot(geometry, plan, view, projection, perspective, width, height, scale, settings,
                            include_provenance, chain_phase, map_amounts, dash_patterns, compact_brush_records, compact_source_alpha)
    ticket = scheduler.request(owner, compute_style, frame)
    try:
        while True:
            ready, value = scheduler.poll(owner, ticket)
            if ready:
                result, object_partition = value
                if object_partition is not None:
                    geometry.object_partition = object_partition
                return result
            yield dict(stage='style-build-wait')
    finally:
        scheduler.cancel(owner)

# SPDX-License-Identifier: GPL-3.0-or-later
"""Conservative reuse of one completed width-independent viewport capture."""

from dataclasses import dataclass
from struct import pack

import numpy as np
from .material_arrays import _CapturedPhasePalette, phase_palette_columns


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
    if isinstance(left, frozenset):
        return (all(type(v) in (str, int, bool) for v in left)
                and all(type(v) in (str, int, bool) for v in right) and left == right)
    if type(left) is _CapturedPhasePalette:
        return (_equal(left.palette, right.palette) and _equal(left.ids, right.ids)
                and _equal(left.names, right.names))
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
        if type(before) is not type(after):
            return False
        fields = _DERIVED_MESH
        # A capture owns a frozen palette and per-face indices derived
        # from the exact same material labels. Comparing two palette objects
        # by identity would invalidate every width-only edit.
        first, second = getattr(before, '_phase_face_palette', None), getattr(after, '_phase_face_palette', None)
        if first is not None and second is not None:
            a = phase_palette_columns(first, before.face_material_names)
            b = phase_palette_columns(second, after.face_material_names)
            if a is None or b is None or not _equal(a, b):
                return False
            fields = fields | {'_phase_face_palette', 'face_material_names'}
        if not _equal(_fields(before, fields), _fields(after, fields)):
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


# Width edits can re-evaluate scene-driven objects. Never suppress a notification:
# keep a per-view, contiguous journal and fully recapture the affected small Mesh.
# A missed update, unexpected ID or genuinely changed input takes the normal path.
_RECOVER = (AttributeError, IndexError, KeyError, RuntimeError, ValueError, TypeError,
            ReferenceError, MemoryError, OverflowError)
_MAX_DIRTY = 4

def _slot_stamp(obj):
    return tuple((s.material.as_pointer(), s.material.name) if s.material else None
                 for s in obj.material_slots)


def _width_context(context, geometry, graph, selectors):
    if graph.mode != 'VIEWPORT' or graph.view_layer.name != context.view_layer.name:
        return None
    rows = []
    points = {}
    for obj in context.view_layer.objects:
        evaluated = obj.evaluated_get(graph)
        world = evaluated.matrix_world
        points[obj.name] = np.asarray(world.translation, np.float64)
        if obj.type != 'MESH' or not obj.visible_get(view_layer=context.view_layer, viewport=context.space_data):
            continue
        mesh = evaluated.data
        slots = [s.material for s in evaluated.material_slots]
        meta = selectors.metadata(obj, slots, np.arange(len(slots), dtype=np.int32))
        rows.append((obj.as_pointer(), obj.data.as_pointer(), obj.name, obj.mode,
                     np.asarray(world, np.float64).tobytes(), len(mesh.vertices),
                     len(mesh.edges), len(mesh.loops), len(mesh.polygons),
                     _slot_stamp(obj), _slot_stamp(evaluated), meta))
    if (len(rows) != len(geometry.meshes) or not _equal(points, geometry.reference_points)
            or tuple(r[0] for r in rows) != geometry.object_identity):
        return None
    return (context.mode, context.space_data.shading.type, context.scene.render.engine, rows)


def _paint_equal(before, after):
    # Include UVs here because the complete capture will be retained.
    return (type(before) is type(after)
            and _equal(_fields(before, {'depth_batch'}), _fields(after, {'depth_batch'})))


class WidthGuard:
    """Stores no live RNA. Owned by one State, invalidated with its Completed."""
    def __init__(self, epoch, stamp):
        self.epoch = epoch
        self.stamp = stamp
        self.pending = set()

    @classmethod
    def capture(cls, context, geometry, epoch):
        from os import environ
        if environ.get('TOON_VIEWPORT_WIDTH_GUARD') == '0':
            return None
        try:
            from .selector_capture import Context
            stamp = _width_context(context, geometry, context.evaluated_depsgraph_get(), Context())
            if stamp is not None:
                return cls(epoch, stamp)
        except _RECOVER:
            return None

    def notice(self, graph, before, epoch):
        if self.epoch != before:
            return False
        try:
            for update in graph.updates:
                block = update.id
                if type(block).__name__ in ('Scene', 'Collection'):
                    continue
                if (type(block).__name__ != 'Object' or block.type != 'MESH'
                        or update.is_updated_transform or not update.is_updated_geometry):
                    return False
                self.pending.add(block.original.as_pointer())
                if len(self.pending) > _MAX_DIRTY:
                    return False
        except _RECOVER:
            return False
        self.epoch = epoch
        return True

    def unchanged(self, context, geometry, epoch, masks):
        if self.epoch != epoch or not self.pending:
            return False
        try:
            from .geometry import Mesh
            from .selector_capture import Context
            graph = context.evaluated_depsgraph_get()
            selectors = Context()
            stamp = _width_context(context, geometry, graph, selectors)
            if not _equal(self.stamp, stamp):
                return False
            checked = set()
            for row, before in zip(stamp[-1], geometry.meshes):
                pointer = row[0]
                if pointer not in self.pending:
                    continue
                if max(row[5:9]) > 8192 or before.pointer != pointer:
                    return False
                obj = context.view_layer.objects.get(row[2])
                if obj is None or obj.as_pointer() != pointer:
                    return False
                after = Mesh(obj, graph, selector_context=selectors)
                after.holdout = pointer in masks
                after.face_offset = before.face_offset
                if not _paint_equal(before, after):
                    return False
                checked.add(pointer)
            if checked != self.pending or self.epoch != epoch:
                return False
            self.pending.clear()
            return True
        except _RECOVER:
            return False

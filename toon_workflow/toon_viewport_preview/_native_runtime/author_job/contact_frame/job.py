# SPDX-License-Identifier: GPL-3.0-or-later
"""Scope the intersection support table and projected rows to one current frame."""
from contextlib import closing
from contextvars import ContextVar
from functools import lru_cache
from os import environ
from time import perf_counter
from unittest.mock import patch

import numpy as np

from .contact_binding import ContactFrame
from .resident_contact_columns import ResidentContactColumns
from ...viewport.cancel_request.ticket import native_cancel_address


_SOURCES = ('world', 'edges', 'pair', 'references', 'supports', 'triangles')
_SLOT = '_contact_frame_request'
_MAX_CACHE_BYTES = 8 * 1024 * 1024
_MAX_RECORDS = 128


def _field(mesh, name, missing=None):
    return mesh.get(name, missing) if isinstance(mesh, dict) else getattr(mesh, name, missing)


def _array_id(value):
    if not isinstance(value, np.ndarray):
        raise TypeError('A contact source identity requires a captured numerical column')
    return value.ctypes.data, value.dtype, value.shape, value.strides


def _source_id(data):
    return tuple(_array_id(data[name]) for name in _SOURCES)


def _mesh_id(meshes):
    result = []
    for mesh in meshes:
        metadata = _field(mesh, 'selector_meta')
        if metadata is not None:
            metadata = (tuple(metadata['objects']), tuple(metadata['collections']), _array_id(metadata['materials']))
        result.append((_field(mesh, 'name'), bool(_field(mesh, 'holdout', False)),
                       _array_id(_field(mesh, 'triangle_polygons')),
                       _array_id(_field(mesh, 'face_material_names')), metadata))
    return tuple(result)


def _camera_id(view, perspective):
    return np.asarray(view, np.float64).tobytes(), bool(perspective)


def _policy_id(compiled, channel, strict):
    groups = []
    for group in compiled['groups']:
        selection = group.get('selection')
        if selection is None:
            matches = (tuple(group['object_ids']), tuple(group['material_names']))
        else:
            matches = tuple(tuple(selection[name]) for name in ('objects', 'collections', 'materials'))
        if channel is None:
            self_intersection = compiled['self_intersection']
        elif strict:
            self_intersection = group['self_channels'][channel]
        else:
            self_intersection = group.get('self_channels', {}).get(channel, compiled['self_intersection'])
        groups.append((group['id'], bool(self_intersection), matches))
    return compiled['policy'], tuple(compiled.get('disabled_materials', ())), tuple(groups)


@lru_cache(maxsize=1)
def _host_projection_supported():
    # Blender's pinned matrix product adds the four individual terms left to right.
    # Keep the old path on a host that uses a different floating-point reduction.
    rng = np.random.default_rng(73906)
    points = rng.normal(size=(128, 2, 3))
    matrix = rng.normal(size=(4, 4))
    homogeneous = np.concatenate((points, np.ones((128, 2, 1))), axis=2)
    terms = homogeneous[:, :, None, :] * matrix[None, None, :, :]
    expected = homogeneous @ matrix.T
    native_order = ((terms[..., 0] + terms[..., 1]) + terms[..., 2]) + terms[..., 3]
    return expected.tobytes() == native_order.tobytes()


class SharedSupports:
    def __init__(self, table, metrics):
        self.table = table
        self.metrics = metrics
        self.decisions = {}
        self.rows = {}
        self.size = 0
        self.paint = False

    def retain(self, destination, key, arrays):
        size = sum(array.nbytes for array in arrays)
        if len(destination) >= _MAX_RECORDS or size > _MAX_CACHE_BYTES - self.size:
            return
        for array in arrays:
            array.flags.writeable = False
        destination[key] = arrays
        self.size += size
        self.metrics['contact_frame_routing_peak_bytes'] = max(
            self.metrics['contact_frame_routing_peak_bytes'], self.size)

    def owners(self, compiled, channels, checkpoint, *, strict_channel=False):
        checkpoint()
        try:
            keys = {channel: _policy_id(compiled, channel, strict_channel) for channel in channels}
            for key in keys.values():
                hash(key)
        except (KeyError, TypeError, ValueError):
            return self.table.owners(compiled, channels, checkpoint, strict_channel=strict_channel)
        result = {}
        missing = []
        for channel, key in keys.items():
            try:
                result[channel] = self.decisions[key]
            except KeyError:
                missing.append(channel)
            else:
                if self.paint:
                    self.metrics['contact_frame_paint_owner_hits'] += 1
        if missing:
            fresh = self.table.owners(compiled, missing, checkpoint, strict_channel=strict_channel)
            for channel, arrays in fresh.items():
                self.retain(self.decisions, keys[channel], arrays)
            result.update(fresh)
        return result

    def source_rows(self, owner, side, ordinal):
        key = id(owner), id(side), ordinal
        cached = self.rows.get(key)
        if cached is not None:
            indices, sides, *_ = cached
            if self.paint:
                self.metrics['contact_frame_paint_route_hits'] += 1
                self.metrics['contact_frame_paint_route_hit_rows'] += len(indices)
            return indices, sides
        indices = np.flatnonzero(owner == ordinal)
        sides = side[indices]
        # Retain the owner/side arrays through the policy cache, preventing IDs from
        # matching a replacement result after a full cache or an unsupported rule.
        if not self.paint and len(indices) and any(owner is a and side is b for a, b in self.decisions.values()):
            self.retain(self.rows, key, (indices, sides))
        return indices, sides


class FrameRequest:
    def __init__(self, data, frame, meshes):
        self.source = data
        self.identity = _source_id(data)
        self.meshes = _mesh_id(meshes)
        self.camera = _camera_id(frame['view'], frame['perspective'])
        self.projection = np.asarray(frame['mvp'], np.float64)
        self.dimensions = frame['width'], frame['height']
        self.support = None
        self.native = None
        self.native_attempted = False
        self.mode = 'phase'

    def matches(self, data, meshes, view, perspective):
        try:
            return (self.identity == _source_id(data) and self.meshes == _mesh_id(meshes)
                    and self.camera == _camera_id(view, perspective))
        except (TypeError, KeyError):
            return False


def install(pencil, dll, stack, metrics, *, cancel_address):
    ownership = pencil('intersection_ownership')
    worker, painter = pencil('intersection_chain_compute'), pencil('intersection_strokes')
    chain, strokes, style = pencil('chain_compute'), pencil('strokes'), pencil('style_job')
    cancel_error = pencil('phase_jobs').PhaseCancelled
    original_support_weights = painter._support_weights
    columns = ResidentContactColumns(dll, painter._weights, metrics, cancel_error)
    standard = ownership.support_context
    compute, paint = chain.compute_snapshot, strokes.build_layers_steps
    adapter = worker.adapt_intersection_phase
    standard_project = adapter.__globals__['_project']
    running = ContextVar('toon_contact_frame_request', default=None)
    stack.enter_context(patch.object(chain,'_ix_p_contact',running,create=True))
    source_rows = ContextVar('toon_contact_frame_rows', default=None)
    projection_supported = _host_projection_supported()
    metrics.update(contact_frame_phase_requests=0, contact_frame_support_tables=0,
                   contact_frame_paint_support_reuses=0, contact_frame_paint_owner_hits=0,
                   contact_frame_paint_route_hits=0, contact_frame_paint_route_hit_rows=0,
                   contact_frame_routing_peak_bytes=0, contact_frame_projection_jobs=0,
                   contact_frame_projection_rows=0, contact_frame_projection_fallback=0,
                   contact_frame_native_build_seconds=0., contact_frame_retained_bytes_peak=0)

    def support_context(cache, data, meshes, view, perspective, checkpoint):
        request = running.get()
        if request is None or not request.matches(data, meshes, view, perspective):
            return standard(cache, data, meshes, view, perspective, checkpoint)
        if request.support is None:
            if request.mode != 'phase':
                return standard(cache, data, meshes, view, perspective, checkpoint)
            request.support = SharedSupports(standard(cache, data, meshes, view, perspective, checkpoint), metrics)
            metrics['contact_frame_support_tables'] += 1
        elif request.mode == 'paint':
            metrics['contact_frame_paint_support_reuses'] += 1
        return request.support

    def build(payload, checkpoint, *, _pose=None):
        if (running.get() is not None or payload.get('include_dash_metric')
                or environ.get('TOON_OUTLINE_CONTACT_FRAME') != '1'):
            return compute(payload, checkpoint, _pose=_pose)
        data = payload.get('intersection', {}).get('sources')
        if not data or not len(data['world']):
            return compute(payload, checkpoint, _pose=_pose)
        try:
            request = FrameRequest(data, payload['frame'], payload['meshes'])
        except (TypeError, KeyError):
            return compute(payload, checkpoint, _pose=_pose)
        context = running.set(request)
        try:
            phase_result = compute(payload, checkpoint, _pose=_pose)
        finally:
            running.reset(context)
        if request.support is not None:
            metrics['contact_frame_phase_requests'] += 1
            if not columns.enabled():
                request.native = None
            phase_result[_SLOT] = request
        return phase_result

    def draw(*args, **kwargs):
        if running.get() is not None:
            return (yield from paint(*args, **kwargs))
        phase = kwargs.get('chain_phase')
        request = phase.pop(_SLOT, None) if isinstance(phase, dict) else None
        if request is None:
            return (yield from paint(*args, **kwargs))
        projection = args[3] if len(args) > 3 else kwargs.get('projection')
        width = args[5] if len(args) > 5 else kwargs.get('width')
        height = args[6] if len(args) > 6 else kwargs.get('height')
        if (width, height) != request.dimensions or np.asarray(projection, np.float64).tobytes() != request.projection.tobytes():
            return (yield from paint(*args, **kwargs))
        request.mode = 'paint'
        request.support.paint = True
        try:
            with closing(paint(*args, **kwargs)) as iterator:
                while True:
                    context = running.set(request)
                    try:
                        progress = next(iterator)
                    except StopIteration as done:
                        return done.value
                    finally:
                        running.reset(context)
                    yield progress
        finally:
            request.native = None

    def phase_adapter(data, **kwargs):
        indices = data.get('_contact_source_indices')
        request = running.get()
        if (request is None or indices is None or not projection_supported
                or not kwargs.get('_phase_only') or kwargs.get('include_arc') or kwargs.get('max_gap_px') != 0.
                or (kwargs['width'], kwargs['height']) != request.dimensions
                or kwargs['full_mvp'].tobytes() != request.projection.tobytes()):
            return adapter(data, **kwargs)
        context = source_rows.set(indices)
        try:
            return adapter(data, **kwargs)
        finally:
            source_rows.reset(context)

    def project(world, matrix, width, height):
        request, indices = running.get(), source_rows.get()
        if request is None or indices is None or len(indices) != len(world):
            return standard_project(world, matrix, width, height)
        if not request.native_attempted:
            request.native_attempted = True
            started = perf_counter()
            try:
                request.native = ContactFrame(dll, request.source, matrix, width, height,
                                              native_cancel_address(cancel_address))
            except ValueError as error:
                if getattr(error, 'status', None) == -7:
                    raise cancel_error('Cancelled native contact frame') from None
            finally:
                metrics['contact_frame_native_build_seconds'] += perf_counter() - started
            if request.native is not None:
                metrics['contact_frame_projection_jobs'] += 1
                metrics['contact_frame_retained_bytes_peak'] = max(
                    metrics['contact_frame_retained_bytes_peak'], request.native.rows.nbytes)
        if request.native is not None:
            if columns.enabled():
                selected = columns.phase(request.native, indices, native_cancel_address(cancel_address))
            else:
                slab = request.native.rows[indices]
                selected = (slab['xy'], slab['clip'][:, :, 3]) if np.all(slab['valid'] & 1) else None
            if selected is not None:
                metrics['contact_frame_projection_rows'] += len(indices)
                return selected
        metrics['contact_frame_projection_fallback'] += len(indices)
        return standard_project(world, matrix, width, height)

    def support_weights(context, data, indices, sides, segments):
        request = running.get()
        if (request is None or request.mode != 'paint' or context is not request.support
                or request.native is None):
            return original_support_weights(context, data, indices, sides, segments)
        return columns.weights(request.native, data, indices, sides, segments, native_cancel_address(cancel_address))

    for module, name, callback in ((worker, 'support_context', support_context),
                                    (painter, '_support_weights', support_weights),
                                    (painter, '_support_context', support_context),
                                    (worker, 'adapt_intersection_phase', phase_adapter),
                                    (chain, 'compute_snapshot', build),
                                    (strokes, 'build_layers_steps', draw), (style, 'build_layers_steps', draw)):
        stack.enter_context(patch.object(module, name, callback))
    stack.enter_context(patch.dict(adapter.__globals__, {'_project': project}))

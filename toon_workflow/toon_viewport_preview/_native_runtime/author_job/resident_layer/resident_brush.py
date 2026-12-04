# SPDX-License-Identifier: GPL-3.0-or-later
"""One native author emission for the distance-reduction layers of a frame."""

from contextlib import closing
from contextvars import ContextVar
import ctypes as ct
from dataclasses import dataclass
from time import perf_counter
from unittest.mock import patch

import numpy as np
from ...viewport.cancel_request.ticket import native_cancel_address


MAX_ROWS = 262_144
MAX_LAYERS = 128
I = ct.c_int64
P = ct.c_void_p


class Reduction(ct.Structure):
    _fields_ = [('curve', P), ('origin', P), ('curve_points', I), ('begin', ct.c_double),
                ('end', ct.c_double), ('kind', I)]


class Input(ct.Structure):
    _fields_ = [(name, P) for name in ('projected', 'world', 'widths', 'alphas', 'rgb', 'phases', 'clip_w',
                                       'lengths', 'segments', 'reductions')]
    _fields_ += [('sources', I), ('world_double', I), ('reduction_count', I), ('size', ct.c_double)]


class Output(ct.Structure):
    _fields_ = [(name, P) for name in ('projected', 'world', 'widths', 'alphas', 'rgb', 'records', 'parents')]
    _fields_ += [('count', I)]


@dataclass(slots=True)
class Recipe:
    descriptor: Input
    storage: tuple
    geometry: object
    layer: dict
    author: dict
    view: object
    projection: object
    checkpoint: object
    destination: dict
    count: int


class PendingRecords:
    """Only the internal stage report sees this before the frame is emitted."""

    def __init__(self, count):
        self.count = count

    def __len__(self):
        return self.count


def address(value):
    return None if value is None else value.ctypes.data


def typed(layer, name, dimensions, types):
    values = layer.get(name)
    if (type(values) is not np.ndarray or values.shape != dimensions or values.dtype.type not in types
            or not values.dtype.isnative):
        raise TypeError(name)
    return np.ascontiguousarray(values)


def retained_reductions(brush, geometry, layer, author, eye):
    rows, arrays = [], []
    for kind, reduction, origin in brush._distance_factors(geometry, layer, author, eye):
        curve = np.ascontiguousarray(reduction['curve'], np.float64)
        center = np.ascontiguousarray(origin, np.float64)
        if curve.ndim != 2 or curve.shape[1] != 2 or center.shape != (3,):
            return None
        if kind not in ('size', 'alpha'):
            return None
        rows.append(Reduction(address(curve), address(center), len(curve), reduction['reduction_start'],
                              reduction['reduction_end'], 0 if kind == 'size' else 1))
        arrays.extend((curve, center))
    return (Reduction * len(rows))(*rows), arrays


def rows_for(count, include_rgb=True):
    """Allocate one contiguous float32 arena for all upscale output lanes."""
    shapes = ((2, 3), (2, 3), (2,), (2,), (2, 3), (3, 4))
    names = ('projected', 'world', 'widths', 'alphas', 'rgb', 'records')
    spans = [count * int(np.prod(shape)) if name != 'rgb' or include_rgb else 0
             for name, shape in zip(names, shapes, strict=True)]
    allocation = np.empty(sum(spans), np.float32)
    outputs = {}
    first = 0
    for name, shape, size in zip(names, shapes, spans, strict=True):
        outputs[name] = allocation[first:first+size].reshape((count, *shape)) if size else None
        first += size
    outputs['parents'] = np.empty(count, np.int64)
    return outputs


class FrameBatch:
    def __init__(self, brush, fallback, export, cancel_address, cancelled_error, metrics):
        self.brush = brush
        self.fallback = fallback
        self.export = export
        self.cancel_address = cancel_address
        self.cancelled_error = cancelled_error
        self.metrics = metrics
        self.layers = []
        self.count = 0
        self.eyes = {}

    def enqueue(self, geometry, layer, author, view, projection, checkpoint):
        brush = self.brush
        sources = len(layer['projected'])
        if not sources or len(self.layers) >= MAX_LAYERS or sources > MAX_ROWS-self.count:
            return None
        if checkpoint is not None:
            checkpoint()
        try:
            projected = typed(layer, 'projected', (sources, 2, 3), (np.float32,))
            world = typed(layer, 'world', (sources, 2, 3), (np.float32, np.float64))
            widths = typed(layer, 'widths', (sources, 2), (np.float32,))
            alphas = typed(layer, 'alphas', (sources, 2), (np.float32,))
            rgb = typed(layer, 'rgb_endpoints', (sources, 2, 3), (np.float32,)) if 'rgb_endpoints' in layer else None
        except TypeError:
            return None
        for name in brush.PRIMITIVE_KEYS:
            if name in layer:
                values = np.asarray(layer[name])
                if values.ndim < 1 or len(values) != sources:
                    return None
        start = perf_counter()
        original = projected.astype(np.float64)
        lengths = brush._reduction_lengths(original[:, 1, :2] - original[:, 0, :2])
        if not np.isfinite(lengths).all() or np.any(lengths > 4 * brush._PRIMITIVE_BUDGET):
            return None
        segments = np.maximum(1, np.ceil(lengths/4).astype(np.int64))
        count = int(segments.sum())
        if count > MAX_ROWS-self.count:
            return None
        phases = layer.get('brush_phase')
        if phases is None:
            phases = brush._reduction_phases(layer, sources, checkpoint)
        phases = np.ascontiguousarray(phases, np.float64).reshape(-1, 2)
        if phases.shape != (sources, 2):
            return None
        clip = None
        if projection is not None:
            matrix = np.asarray(projection)
            if matrix.shape != (4, 4):
                return None
            clip = np.ascontiguousarray(world @ matrix[3, :3] + matrix[3, 3], dtype=np.float64)
        view_matrix = np.asarray(view, np.float64)
        camera = view_matrix.tobytes()
        if camera not in self.eyes:
            self.eyes[camera] = np.linalg.inv(view_matrix)[:3, 3]
        reduced = retained_reductions(brush, geometry, layer, author, self.eyes[camera])
        if reduced is None:
            return None
        reductions, arrays = reduced
        columns = projected, world, widths, alphas, rgb, phases, clip, lengths, segments
        descriptor = Input(*(address(column) for column in columns), ct.addressof(reductions), sources,
                           int(world.dtype == np.float64), len(reductions), author['stroke']['size'])
        destination, report = brush._finish_layer(layer.copy(), author, PendingRecords(count), sources, compact=True)
        self.layers.append(Recipe(descriptor, (*columns, reductions, *arrays), geometry, layer, author, view,
                                  projection, checkpoint, destination, count))
        self.count += count
        self.metrics['resident_brush_prepare_seconds'] += perf_counter() - start
        return destination, report

    def publish(self):
        if not self.layers:
            return
        inputs = (Input * len(self.layers))(*(job.descriptor for job in self.layers))
        arena = rows_for(self.count, any(job.descriptor.rgb for job in self.layers))
        starts, cursor = [], 0
        outputs = []
        fields = ('projected', 'world', 'widths', 'alphas', 'rgb', 'records', 'parents')
        for job in self.layers:
            if job.checkpoint is not None:
                job.checkpoint()
            selection = slice(cursor, cursor + job.count)
            starts.append(selection)
            outputs.append(Output(*(address(arena[name][selection]) if name != 'rgb' or job.descriptor.rgb else None
                                    for name in fields), job.count))
            cursor = selection.stop
        descriptors = (Output * len(outputs))(*outputs)
        start = perf_counter()
        status = self.export(inputs, descriptors, len(inputs), native_cancel_address(self.cancel_address))
        self.metrics['resident_brush_native_seconds'] += perf_counter() - start
        if status == 1:
            raise self.cancelled_error('Native resident brush batch cancelled')
        if status:
            # Preserve the scalar path's numeric and first-error behavior. No
            # partially emitted native lane has reached the external result.
            self.metrics['resident_brush_batch_fallbacks'] += 1
            for job in self.layers:
                result, _ = self.fallback(job.geometry, job.layer, job.author, job.view, job.projection,
                                          job.checkpoint, compact=True)
                # Line hierarchy may already have assigned the final layer metadata.
                for name in (*self.brush.PRIMITIVE_KEYS, 'brush_effect_rows'):
                    if name in result:
                        job.destination[name] = result[name]
            return
        self.metrics['resident_brush_batches'] += 1
        self.metrics['resident_brush_layers'] += len(inputs)
        self.metrics['resident_brush_rows'] += self.count
        start = perf_counter()
        for job, selection in zip(self.layers, starts, strict=True):
            if job.checkpoint is not None:
                job.checkpoint()
            parents = arena['parents'][selection]
            for name in self.brush.PRIMITIVE_KEYS:
                if name not in job.layer:
                    continue
                if name in self.brush._RESAMPLED_FIELDS:
                    job.destination[name] = arena[name][selection]
                elif name == 'rgb_endpoints':
                    job.destination[name] = arena['rgb'][selection]
                else:
                    job.destination[name] = np.asarray(job.layer[name])[parents]
            job.destination['brush_effect_rows'] = arena['records'][selection]
        self.metrics['resident_brush_publish_seconds'] += perf_counter() - start


def install(pencil, dll, stack, metrics, *, cancel_address=None):
    """Install after the existing authorship and raster hooks, without changing GPU state."""
    brush = pencil('brush_engine')
    strokes = pencil('strokes')
    original_reduction = brush._apply_reduction
    original_build = strokes.build_layers_steps
    cancelled_error = pencil('phase_jobs').PhaseCancelled
    active = ContextVar('resident_author_brush', default=None)
    abi = dll.toon_resident_brush_abi
    abi.argtypes, abi.restype = [], ct.c_uint32
    if abi() != 1:
        raise RuntimeError('Unknown resident brush ABI version')
    export = dll.toon_resident_brush_batch
    export.argtypes, export.restype = [ct.POINTER(Input), ct.POINTER(Output), I, P], ct.c_int
    metrics.update(resident_brush_batches=0, resident_brush_layers=0, resident_brush_rows=0,
                   resident_brush_prepare_seconds=0., resident_brush_native_seconds=0.,
                   resident_brush_publish_seconds=0., resident_brush_batch_fallbacks=0)

    def reduction(geometry, layer, row, view, projection, checkpoint=None, *, compact=False):
        queue = active.get()
        if queue is not None and compact:
            prepared = queue.enqueue(geometry, layer, row, view, projection, checkpoint)
            if prepared is not None:
                return prepared
        return original_reduction(geometry, layer, row, view, projection, checkpoint=checkpoint, compact=compact)

    def build(*args, **kwargs):
        if active.get() is not None or not kwargs.get('compact_brush_records', False):
            return (yield from original_build(*args, **kwargs))
        queue = FrameBatch(brush, original_reduction, export, cancel_address, cancelled_error, metrics)
        with closing(original_build(*args, **kwargs)) as steps:
            while True:
                token = active.set(queue)
                try:
                    progress = next(steps)
                except StopIteration as done:
                    queue.publish()
                    return done.value
                finally:
                    active.reset(token)
                yield progress

    stack.enter_context(patch.object(brush, '_apply_reduction', reduction))
    stack.enter_context(patch.object(strokes, 'build_layers_steps', build))
    stack.enter_context(patch.object(pencil('style_job'), 'build_layers_steps', build))

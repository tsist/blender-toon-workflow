# SPDX-License-Identifier: GPL-3.0-or-later
"""Borrow post-clip columns through one C++ request and publish its layers in order."""
from contextlib import closing
from contextvars import ContextVar
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from inspect import getsource
from textwrap import dedent
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ...object_job.frame_projection.borrow import LeaseFactory
from ...viewport.cancel_request.ticket import native_cancel_address


I = ct.c_int64
P = ct.c_void_p
STATUS = ('ready', 'reference', 'projection', 'length', 'budget', 'arithmetic')


@lru_cache(maxsize=1)
def qualified_numpy():
    # Certify the exact two-term addition order used by the pinned matmul and
    # the scalar norm alternatives used for rare quantization boundaries.
    rng = np.random.default_rng(512943)
    for count in (1, 17, 1024):
        delta = rng.normal(size=(count, 2))
        offsets = rng.normal(size=(count, 2, 2))
        want = (offsets @ delta[:, :, None])[..., 0]
        actual = offsets[..., 0]*delta[:, 0, None]+offsets[..., 1]*delta[:, 1, None]
        if not np.array_equal(actual, want):
            return False
        squared = (delta[:, None, :] @ delta[:, :, None])[:, 0, 0]
        if not np.array_equal(squared, delta[:, 0]**2+delta[:, 1]**2):
            return False
    return True


def volume(array, shape, dtype):
    if type(array) is not np.ndarray or array.shape != shape or array.dtype != dtype or not array.flags.aligned:
        raise TypeError('Unsupported brush source column')
    return np.ascontiguousarray(array)


class DeferredReport(dict):
    pass


@dataclass(slots=True)
class Recipe:
    descriptor: object
    storage: tuple
    arguments: tuple
    destination: dict
    report: dict


class Native:
    def __init__(self, dll, module, references):
        self.module = module
        self.references = references

        class Input(ct.Structure):
            _fields_ = [('brush', module.Input), ('ids', P), ('xy', P), ('phases', P), ('reference_count', I)]

        class Layer(ct.Structure):
            _fields_ = [('brush', module.Output), ('source_ids', P), ('status', I)]

        class Frame(ct.Structure):
            _fields_ = [('layers', ct.POINTER(Layer)), *[(name, I) for name in (
                'layer_count', 'active_layers', 'active_sources', 'active_rows', 'length_checks_refined', 'bytes')],
                        ('prepare_seconds', ct.c_double), ('paint_seconds', ct.c_double)]

        self.Input, self.Frame = Input, Frame
        abi = dll.toon_resident_brush_frame_abi
        abi.argtypes, abi.restype = [], ct.c_uint32
        if abi() != 1:
            raise ValueError('Unrecognized resident brush frame ABI')
        self.submit = dll.toon_resident_brush_frame
        self.submit.argtypes, self.submit.restype = [ct.POINTER(Input), I, P, ct.POINTER(P)], ct.c_int
        self.read = dll.toon_resident_brush_frame_read
        self.read.argtypes, self.read.restype = [P, ct.POINTER(Frame)], ct.c_int
        self.release = dll.toon_resident_brush_frame_release
        self.release.argtypes, self.release.restype = [P], None
        self.lease = LeaseFactory(dll, 'toon_resident_brush_frame_release')


class FrameBatch:
    def __init__(self, native, brush, fallback, _export, cancel_address, cancelled_error, metrics):
        self.native = native
        self.brush = brush
        self.fallback = fallback
        self.cancel_address = cancel_address
        self.cancelled_error = cancelled_error
        self.metrics = metrics
        self.sources = 0
        self.layers = []
        self.eyes = {}

    def enqueue(self, geometry, layer, author, view, projection, checkpoint):
        local = self.native.module
        count = len(layer['projected'])
        if not count or len(self.layers) >= local.MAX_LAYERS or count > local.MAX_ROWS-self.sources:
            return None
        if checkpoint is not None:
            checkpoint()
        begin = perf_counter()
        try:
            projected = local.typed(layer, 'projected', (count, 2, 3), (np.float32,))
            world = local.typed(layer, 'world', (count, 2, 3), (np.float32, np.float64))
            widths = local.typed(layer, 'widths', (count, 2), (np.float32,))
            alphas = local.typed(layer, 'alphas', (count, 2), (np.float32,))
            rgb = local.typed(layer, 'rgb_endpoints', (count, 2, 3), (np.float32,)) if 'rgb_endpoints' in layer else None
            explicit, ids = layer.get('brush_phase'), layer.get('alpha_source_ids')
            if explicit is not None:
                explicit = volume(explicit, (count, 2), np.dtype('=f8'))
            if ids is not None:
                ids = volume(ids, (count,), np.dtype('=i8'))
            references, source_xy, source_phase = layer.get('alpha_references'), None, None
            reference_count = 0
            if ids is not None and explicit is None:
                if type(references) is not self.native.references:
                    raise TypeError('Reference rows must have detached native columns')
                reference_count = len(references)
                source_xy = volume(references.xy, (reference_count, 2, 2), np.dtype('=f8'))
                source_phase = volume(references.phases, (reference_count, 2), np.dtype('=f8'))
        except TypeError:
            self.metrics['brush_frame_python_guard_layers'] += 1
            return None
        for name in self.brush.PRIMITIVE_KEYS:
            if name in layer:
                values = np.asarray(layer[name])
                if values.ndim < 1 or len(values) != count:
                    return None
        clip = None
        if projection is not None:
            matrix = np.asarray(projection)
            if matrix.shape != (4, 4):
                return None
            clip = np.ascontiguousarray(world @ matrix[3, :3] + matrix[3, 3], np.float64)
        view_matrix = np.asarray(view, np.float64)
        camera = view_matrix.tobytes()
        if camera not in self.eyes:
            self.eyes[camera] = np.linalg.inv(view_matrix)[:3, 3]
        reduced = local.retained_reductions(self.brush, geometry, layer, author, self.eyes[camera])
        if reduced is None:
            return None
        reductions, curves = reduced
        columns = (projected, world, widths, alphas, rgb, explicit, clip)
        common = local.Input(*(local.address(column) for column in columns), None, None, ct.addressof(reductions),
                             count, int(world.dtype == np.float64), len(reductions), author['stroke']['size'])
        descriptor = self.native.Input(common, local.address(ids), local.address(source_xy),
                                       local.address(source_phase), reference_count)
        destination, report = self.brush._finish_layer(layer.copy(), author, local.PendingRecords(count), count, compact=True)
        report = DeferredReport(report)
        args = (geometry, layer, author, view, projection, checkpoint)
        self.layers.append(Recipe(descriptor, (*columns, ids, source_xy, source_phase, reductions, *curves),
                                  args, destination, report))
        self.sources += count
        self.metrics['resident_brush_prepare_seconds'] += perf_counter()-begin
        return destination, report

    def fallback_layer(self, job):
        result, report = self.fallback(*job.arguments, compact=True)
        for name in (*self.brush.PRIMITIVE_KEYS, 'brush_effect_rows'):
            if name in result:
                job.destination[name] = result[name]
        job.report['output_primitives'] = report['output_primitives']

    def publish(self):
        if not self.layers:
            return
        native = self.native
        inputs = (native.Input * len(self.layers))(*(job.descriptor for job in self.layers))
        owner = P()
        start = perf_counter()
        status = native.submit(inputs, len(inputs), native_cancel_address(self.cancel_address), ct.byref(owner))
        self.metrics['resident_brush_native_seconds'] += perf_counter()-start
        if status == 1:
            raise self.cancelled_error('Native resident brush frame cancelled')
        if status or not owner:
            self.metrics['resident_brush_batch_fallbacks'] += 1
            for job in self.layers:
                self.fallback_layer(job)
            return
        frame = native.Frame()
        lease = None
        try:
            if native.read(owner, ct.byref(frame)) or frame.layer_count != len(self.layers):
                raise RuntimeError('Native brush frame returned an invalid layer census')
            lease = native.lease(owner.value)
            self.publish_layers(frame, lease)
        finally:
            if lease is None:
                native.release(owner)

    def publish_layers(self, frame, lease):
        start = perf_counter()
        fields = (('projected', 'projected', (2, 3)), ('world', 'world', (2, 3)),
                  ('widths', 'widths', (2,)), ('alphas', 'alphas', (2,)), ('rgb_endpoints', 'rgb', (2, 3)),
                  ('brush_effect_rows', 'records', (3, 4)))
        self.metrics['resident_brush_batches'] += int(frame.active_layers > 0)
        self.metrics['resident_brush_layers'] += frame.active_layers
        self.metrics['resident_brush_rows'] += frame.active_rows
        self.metrics['brush_frame_input_rows'] += frame.active_sources
        self.metrics['brush_frame_native_prepare_seconds'] += frame.prepare_seconds
        self.metrics['brush_frame_native_paint_seconds'] += frame.paint_seconds
        self.metrics['brush_frame_refined_lengths'] += frame.length_checks_refined
        self.metrics['brush_frame_native_bytes'] = max(self.metrics['brush_frame_native_bytes'], frame.bytes)
        for index, job in enumerate(self.layers):
            layer, checkpoint = job.arguments[1], job.arguments[-1]
            if checkpoint is not None:
                checkpoint()
            native = frame.layers[index]
            if native.status:
                self.metrics['brush_frame_fallback_' + STATUS[native.status]] += 1
                self.fallback_layer(job)
                continue
            output = native.brush
            count = output.count
            parents = lease.array(output.parents, np.int64, (count,))
            sealed = set()
            for name, field, shape in fields:
                address = getattr(output, field)
                if address:
                    job.destination[name] = lease.array(address, np.float32, (count, *shape))
                    sealed.add(name)
            if native.source_ids:
                job.destination['alpha_source_ids'] = lease.array(native.source_ids, np.int64, (count,))
                self.metrics['brush_frame_native_alpha_ids'] += count
                sealed.add('alpha_source_ids')
            from .... import stream_index
            source={name:layer[name] for name in self.brush.PRIMITIVE_KEYS if name in layer and name not in sealed}
            columns=stream_index.mapped(parents,len(layer['projected']),source)
            if columns is None:
                for name,values in source.items():job.destination[name]=np.asarray(values)[parents]
            else:
                job.destination.update(columns)
            job.report['output_primitives'] = count
        self.metrics['resident_brush_publish_seconds'] += perf_counter()-start


def install(pencil, dll, stack, metrics, *, cancel_address=None, enabled=True, activation=None, native_dll=None):
    resident = pencil('_native_runtime.author_job.resident_layer.resident_brush')
    resident.install(pencil, dll, stack, metrics, cancel_address=cancel_address)
    metrics.update(brush_frame_input_rows=0, brush_frame_native_alpha_ids=0, brush_frame_native_prepare_seconds=0.,
                   brush_frame_native_paint_seconds=0., brush_frame_native_bytes=0, brush_frame_refined_lengths=0,
                   brush_frame_python_guard_layers=0, brush_frame_guarded_dash_frames=0,
                   **{f'brush_frame_fallback_{name}': 0 for name in STATUS[1:]})
    if not enabled or not qualified_numpy():
        return
    brush = pencil('brush_engine')
    try:
        _bounds=dll.toon_run_bounds_bh
    except AttributeError:
        _bounds=None
    if _bounds is not None:
        _bounds.argtypes=[I,I,P,P,P,P,P,P,P]
        _bounds.restype=ct.c_int
        stack.enter_context(patch.object(pencil('strokes'),'_union_bh',_bounds))

    native = Native(dll if native_dll is None else native_dll, resident, pencil('source_alpha_columns').References)
    legacy = resident.FrameBatch
    active = ContextVar('resident_brush_frame_eligible', default=False)
    dash_metric = pencil('dash_controls').needs_metric

    def select(*arguments):
        return FrameBatch(native, *arguments) if active.get() else legacy(*arguments)

    def with_mode(base):
        def build(*args, **kwargs):
            dashed = dash_metric(kwargs.get('dash_patterns') or {})
            permitted = (not dashed and np.geterr() == brush._DEFAULT_NUMPY_ERRORS
                         and (activation is None or activation()))
            if dashed:
                metrics['brush_frame_guarded_dash_frames'] += 1
            with closing(base(*args, **kwargs)) as steps:
                while True:
                    token = active.set(permitted)
                    try:
                        progress = next(steps)
                    except StopIteration as done:
                        return done.value
                    finally:
                        active.reset(token)
                    yield progress
        return build

    def publish_report(actual, report):
        if isinstance(report, DeferredReport):
            report['actual'] = actual
            return report
        return dict(actual=actual, **report)

    source = dedent(getsource(brush.apply_layers))
    anchor = 'reports.append(dict(actual=actual,**report))'
    if source.count(anchor) != 1:
        raise RuntimeError('The brush effect report handoff has changed')
    scope = {}
    stack.enter_context(patch.object(brush, '_native_brush_report', publish_report, create=True))
    exec(compile(source.replace(anchor, 'reports.append(_native_brush_report(actual, report))'),
                 '<owned native brush report>', 'exec'), vars(brush), scope)
    stack.enter_context(patch.object(brush, 'apply_layers', scope['apply_layers']))
    stack.enter_context(patch.object(resident, 'FrameBatch', select))
    for module in (pencil('strokes'), pencil('style_job')):
        stack.enter_context(patch.object(module, 'build_layers_steps', with_mode(module.build_layers_steps)))

# SPDX-License-Identifier: GPL-3.0-or-later
"""Native author fragments with shared Object coverage and one final allocation."""

import ctypes as ct
from functools import lru_cache
from math import prod
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ..object_job.frame_projection.borrow import LeaseFactory
from ..object_job.interval_output.columns import IntervalTable
from ..viewport.cancel_request.ticket import native_cancel_address


P, I = ct.c_void_p, ct.c_int64


class SpanColumn(ct.Structure):
    _fields_ = [('edges', P), ('starts', P), ('spans', P), ('edge_count', I), ('span_count', I)]

    @classmethod
    def from_column(cls, column):
        edges, starts, spans = column.edges, column.starts, column.spans
        if (edges.dtype != np.int64 or starts.dtype != np.int64 or spans.dtype != np.float64
                or edges.ndim != 1 or starts.shape != (len(edges)+1,) or spans.shape != (len(spans),2)
                or not all(x.flags.c_contiguous and x.flags.aligned for x in (edges,starts,spans))
                or starts[0] != 0 or starts[-1] != len(spans)):
            raise TypeError('Unsupported Object coverage layout')
        return cls(edges.ctypes.data, starts.ctypes.data, spans.ctypes.data, len(edges), len(spans))


class LayerCut(ct.Structure):
    _fields_ = [('edges', P), ('bits', P), ('outline', SpanColumn), ('object', SpanColumn)]


class Output(ct.Structure):
    _fields_ = [(name, P) for name in ('projected','world','widths','alphas','parents','category_bits','preclassified')]


class Counts(ct.Structure):
    _fields_ = [(name, I) for name in ('selected','emitted','clipped','final_count','blocks','workers')]


Allocator = ct.CFUNCTYPE(ct.c_int, I, ct.POINTER(Output))
OUTPUT = (('projected',(2,3),np.float32), ('world',(2,3),np.float64),
          ('widths',(2,),np.float32), ('alphas',(2,),np.float32), ('parents',(),np.int64))
CUT_OUTPUT = (('category_bits',(),np.uint16), ('preclassified',(),np.bool_))
SOURCE_OUTPUT = (('source_xy',(2,2),np.float64), ('source_weights',(2,),np.float64))
LAYER_LIMIT = 262_144
GROUP_LAYERS = 4096
GROUP_BYTES = 256 * 1024**2


class GroupRow(ct.Structure):
    _fields_ = [('stats', Counts)] + Output._fields_ + [
        ('source_xy', P), ('source_weights', P), ('source_count', I)]


class GroupView(ct.Structure):
    _fields_ = [('layers', ct.POINTER(GroupRow)), ('layer_count', I), ('retained_bytes', I)]


class OwnedLayerGroup:
    """Borrow immutable native output while any NumPy view still needs it."""

    @classmethod
    def bind(cls, dll, input_type):
        version = getattr(dll, 'toon_layer_group_abi', None)
        if version is None:
            return None
        version.argtypes, version.restype = [], ct.c_uint32
        if version() != 1:
            return None
        if any(getattr(dll, 'toon_layer_group_' + name, None) is None
               for name in ('submit', 'query', 'release')):
            return None
        return cls(dll, input_type)

    def __init__(self, dll, input_type):
        class GroupInput(ct.Structure):
            _fields_ = [('style', ct.POINTER(input_type)), ('cut', ct.POINTER(LayerCut))]

        self._input = GroupInput
        self._submit = dll.toon_layer_group_submit
        self._submit.argtypes = [ct.POINTER(GroupInput), I, P, ct.POINTER(ct.c_int), ct.POINTER(I)]
        self._submit.restype = P
        self._query = dll.toon_layer_group_query
        self._query.argtypes, self._query.restype = [P, ct.POINTER(GroupView)], ct.c_int
        self._release = dll.toon_layer_group_release
        self._release.argtypes, self._release.restype = [P], None
        # Only a successfully borrowed result needs to pin the DLL past the worker scope.
        self._lease = LeaseFactory(dll, 'toon_layer_group_release')

    def submit(self, requests, cancel):
        requests = tuple(requests)
        if len(requests) > GROUP_LAYERS:
            return None, -1, -1, 0
        inputs = (self._input * len(requests))(*(
            self._input(ct.pointer(args), ct.pointer(cut) if cut is not None else None)
            for args, cut in requests))
        status, failed_layer = ct.c_int(), I(-1)
        address = self._submit(inputs, len(inputs), cancel, ct.byref(status), ct.byref(failed_layer))
        if not address:
            return None, status.value or -1, failed_layer.value, 0

        lease = None
        try:
            if status.value != 0 or failed_layer.value != -1:
                return None, status.value or -1, failed_layer.value, 0
            view = GroupView()
            if (self._query(address, ct.byref(view)) or view.layer_count != len(requests)
                    or (requests and not view.layers)
                    or not 0 <= view.retained_bytes <= GROUP_BYTES):
                return None, -1, -1, 0
            packed = []
            required_bytes = 0
            for index, (args, cut) in enumerate(requests):
                row = view.layers[index]
                stats = Counts.from_buffer_copy(row.stats)
                if (row.source_count != args.count or not 0 <= row.source_count <= 131_072
                        or not 0 <= stats.final_count <= LAYER_LIMIT):
                    return None, -1, index, 0
                lanes = OUTPUT + (CUT_OUTPUT if cut is not None else ())
                columns = []
                for definition, count in ((lanes, stats.final_count), (SOURCE_OUTPUT, row.source_count)):
                    for name, shape, dtype in definition:
                        pointer = getattr(row, name)
                        kind = np.dtype(dtype)
                        if count and (not pointer or pointer % kind.alignment):
                            return None, -1, index, 0
                        shape = (count, *shape)
                        required_bytes += prod(shape) * kind.itemsize
                        columns.append((name, pointer, kind, shape))
                packed.append((columns, stats))
            if required_bytes > view.retained_bytes:
                return None, -1, -1, 0
            lease = self._lease(address)
            return tuple(({name: lease.array(pointer, dtype, shape) for name, pointer, dtype, shape in columns},
                          stats) for columns, stats in packed), 0, -1, view.retained_bytes
        finally:
            # A declined query, invalid view, or error before ownership transfer
            # cannot leave a native handle in the worker's result queue.
            if lease is None:
                self._release(address)


@lru_cache(maxsize=1)
def host_cut_arithmetic():
    rng = np.random.default_rng(17845)
    delta = rng.normal(size=(256,3))
    relative = rng.normal(size=(256,2,3))
    length2 = (delta[:,None,:] @ delta[:,:,None])[:,0,0]
    numerator = (relative @ delta[:,:,None])[:,:,0]
    terms = relative * delta[:,None,:]
    squares = delta * delta
    return (np.array_equal(length2,(squares[:,0]+squares[:,1])+squares[:,2])
            and np.array_equal(numerator,(terms[:,:,0]+terms[:,:,1])+terms[:,:,2]))


def cut_input(context, provenance, count):
    if context is None or not provenance or not host_cut_arithmetic():
        return None
    _, mesh, channel, partition = context
    table = partition.get('intervals') if partition is not None else None
    if type(table) is not IntervalTable or channel not in ('VISIBLE','HIDDEN'):
        return None
    edges = provenance['source_indices']
    bits = provenance['category_bits']
    if (edges.dtype != np.int64 or bits.dtype != np.uint16 or edges.shape != (count,) or bits.shape != (count,)
            or not all(x.flags.c_contiguous and x.flags.aligned for x in (edges,bits))):
        return None
    try:
        outline = SpanColumn.from_column(table.columns(mesh,channel,'outline'))
        objects = SpanColumn.from_column(table.columns(mesh,channel,'object'))
    except TypeError:
        return None
    return LayerCut(edges.ctypes.data, bits.ctypes.data, outline, objects)


def install(pencil, dll, stack, metrics, input_type, cancel_address):
    export = dll.toon_layer_stream
    export.argtypes = [ct.POINTER(input_type),ct.POINTER(LayerCut),P,P,Allocator,P,ct.POINTER(Counts)]
    export.restype = ct.c_int
    owned = OwnedLayerGroup.bind(dll, input_type)
    module = pencil('object_fragments')
    original_cut = module.cut
    cancelled_error = pencil('phase_jobs').PhaseCancelled
    metrics.update(layer_stream_calls=0,layer_stream_fused_cuts=0,layer_stream_rows=0,layer_stream_seconds=0.,
                   layer_stream_owned_output_enabled=owned is not None,layer_stream_owned_calls=0,
                   layer_stream_owned_payload_bytes_total=0,layer_stream_owned_largest_group_bytes=0)

    def cut(fragments, mesh, mesh_index, channel, partition, *args, **kwargs):
        context = fragments.pop('_completed_native_cut', None)
        if context is None:
            return original_cut(fragments, mesh, mesh_index, channel, partition, *args, **kwargs)
        original, index, side, intervals = context
        if (original is not mesh or index != mesh_index or side != channel
                or intervals['intervals'] is not partition['intervals'] or kwargs.get('line_functions')):
            raise RuntimeError('Object coverage changed during one detached brush route')
        if kwargs.get('checkpoint') is not None:
            kwargs['checkpoint']()
        return fragments

    stack.enter_context(patch.object(module,'cut',cut))

    def legacy(args, source_xy, weights, descriptor, cancel):
        if source_xy is None:
            source_xy = np.empty((args.count, 2, 2), np.float64)
        if weights is None:
            weights = np.empty((args.count, 2), np.float64)
        allocated = {}
        failure = []

        @Allocator
        def allocate(count, output):
            try:
                if not 0 <= count <= LAYER_LIMIT:
                    raise ValueError('Invalid native layer output size')
                lanes = OUTPUT + (CUT_OUTPUT if descriptor is not None else ())
                for name, dimensions, dtype in lanes:
                    arr = np.empty((count,*dimensions),dtype)
                    allocated[name] = arr
                    setattr(output.contents,name,arr.ctypes.data)
                return 1
            except BaseException as exc:
                failure.append(exc)
                return 0

        counts = Counts()
        status = export(ct.byref(args),ct.byref(descriptor) if descriptor is not None else None,
                        source_xy.ctypes.data,weights.ctypes.data,allocate,cancel,ct.byref(counts))
        if failure:
            raise failure[0]
        if not status:
            allocated.update(source_xy=source_xy, source_weights=weights)
        return allocated, counts, status

    def run(args, source_xy, weights, context, provenance):
        descriptor = cut_input(context, provenance, args.count)
        cancel = native_cancel_address(cancel_address)
        start = perf_counter()
        if owned is not None and source_xy is None and weights is None:
            rows, status, _, retained = owned.submit(((args, descriptor),), cancel)
            if rows is not None:
                allocated, counts = rows[0]
                metrics['layer_stream_owned_calls'] += 1
                metrics['layer_stream_owned_payload_bytes_total'] += retained
                metrics['layer_stream_owned_largest_group_bytes'] = max(
                    metrics['layer_stream_owned_largest_group_bytes'], retained)
        else:
            allocated, counts, status = legacy(args, source_xy, weights, descriptor, cancel)
        metrics['layer_stream_seconds'] += perf_counter()-start
        if status == -7:
            raise cancelled_error('Cancelled native layer stream')
        if status:
            key = 'layer_stream_fallback_' + str(abs(status))
            metrics[key] = metrics.get(key,0)+1
            return None
        metrics['layer_stream_calls'] += 1
        metrics['layer_stream_rows'] += counts.final_count
        if descriptor is not None:
            metrics['layer_stream_fused_cuts'] += 1
            allocated['_completed_native_cut'] = context
        return allocated, counts

    return run

# SPDX-License-Identifier: GPL-3.0-or-later
"""Bind the unified library's detached priority and Line route job."""

import ctypes as ct
from collections import namedtuple
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ...object_job.frame_projection.borrow import LeaseFactory
from .prepared_input import PreparedInputs


P, I, I32 = ct.c_void_p, ct.c_int64, ct.c_int32
LEGACY, WIRE, EXPLICIT = range(3)
CATEGORIES = {name: index for index, name in enumerate(
    ('outline', 'smooth', 'material', 'selected', 'normal_angle', 'wireframe', 'object'))}
_selection_only = ContextVar('toon_author_route_selection_only', default=False)
SelectedRoutes = namedtuple('SelectedRoutes', ['selections'])


@contextmanager
def selected_routes():
    """Declare that a consumer reads the ordered sparse rows exclusively."""
    token = _selection_only.set(True)
    try:
        yield
    finally:
        _selection_only.reset(token)


class Group(ct.Structure):
    _fields_ = [('faces', P)] + [(name, I32) for name in ('first', 'last', 'mode', 'whole')]


class Rule(ct.Structure):
    _fields_ = [('minimum', ct.c_double), ('maximum', ct.c_double)] + [
        (name, I32) for name in ('category', 'include_open', 'partition')]


class Output(ct.Structure):
    _fields_ = [(name, I32) for name in ('group', 'first', 'last', 'kinds')]


class Input(ct.Structure):
    _fields_ = [(name, P) for name in (
        'counts', 'faces0', 'faces1', 'kinds', 'facing', 'silhouette', 'smoothing',
        'material', 'selected', 'parent', 'object_open', 'angle', 'groups', 'rules', 'output_rules', 'outputs')]
    _fields_ += [(name, I) for name in ('edges', 'faces', 'original', 'group_count',
                                       'rule_count', 'output_rule_count', 'output_count')]
    _fields_ += [('enabled_kinds', I32), ('workers', I32)]


class View(ct.Structure):
    _fields_ = [(name, P) for name in (
        'kinds', 'owners', 'sides', 'offsets', 'ids', 'selected_sides', 'selected_kinds', 'bits')]
    _fields_ += [('rows', I), ('status', I)]


def pointer(column):
    if column is None:
        return None
    return column.ctypes.data if isinstance(column, np.ndarray) else ct.addressof(column)


def detached(address, scalar, count):
    if not count:
        return np.empty(0, dtype=scalar)
    storage = (scalar*count).from_address(address)
    return np.ctypeslib.as_array(storage).copy()


class _AuthorRows:
    def __init__(self):
        self.groups, self.rules, self.outputs = [], [], []
        self.indices, self.keys, self.membership = [], [], []

    def output(self, index, group, slot, actual, channel, rules=(), kinds=0):
        first = len(self.indices)
        self.indices.extend(rules)
        self.outputs.append(Output(index, first, len(self.indices), kinds))
        self.keys.append((index, group.id, slot, actual, channel))

    def explicit(self, router, index, group, profile, visibility, angles):
        for channel in router.CHANNELS:
            if not router._channel_enabled(group, channel):
                continue
            outputs = {}
            for rule in profile:
                if not rule.enabled or rule.channel != channel:
                    continue
                number = len(self.rules)
                # NumPy compares a float16/float32 array to a Python scalar in
                # the array dtype. Widen only after that same endpoint rounding.
                limits = (angles(rule.min_angle), angles(rule.max_angle))
                self.rules.append(Rule(*limits, CATEGORIES[rule.category], rule.include_open, rule.partition))
                if group.runtime_enabled and visibility in (channel, 'BOTH'):
                    slot, indices = outputs.setdefault(rule.actual, (rule.slot, []))
                    router._need(slot == rule.slot, 'edge routes for one actual must share one canonical slot')
                    indices.append(number)
            for actual, (slot, indices) in outputs.items():
                self.output(index, group, slot, actual, channel, indices)

    def wire(self, router, index, group, record, visibility):
        if not group.runtime_enabled:
            return
        for channel, enabled, slot in (
                ('VISIBLE', record.visible, router.WIRE_VISIBLE_SLOT),
                ('HIDDEN', record.hidden, router.WIRE_HIDDEN_SLOT)):
            if enabled and visibility in (channel, 'BOTH'):
                self.output(index, group, slot, group.actuals_by_slot.get(slot), channel)

    def legacy(self, router, index, group, visibility):
        if not group.runtime_enabled:
            return
        by_slot = {}
        for kind, slot, enabled in ((1, 'silhouette_brush', group.silhouette_enabled),
                                    (2, 'brush', True), (3, 'smoothing_brush', group.smoothing_enabled),
                                    (4, 'marked_brush', group.marked_enabled)):
            if enabled is False:
                continue
            slot = slot if slot in group.available_slots else 'brush'
            by_slot[slot] = by_slot.get(slot, 0) | (1 << kind)
        for slot in group.brush_slots:
            if not by_slot.get(slot):
                continue
            for channel in router.CHANNELS:
                if router._channel_enabled(group, channel) and visibility in (channel, 'BOTH'):
                    self.output(index, group, slot, group.actuals_by_slot.get(slot), channel, kinds=by_slot[slot])



def _profile_key(groups, predicates):
    # All fields consumed by _edge_profiles. Keep scalars typed: int 1
    # cannot inherit certification of True. Non-plain records use baseline.
    rows=[]
    count=0
    for group in groups:
        record=group.edge_sources
        if (type(record) is not dict or record.get('enabled') is not True or
                type(record.get('group')) is not str or type(group.id) is not str or
                type(group.object_partition) is not bool or type(group.actuals_by_slot) is not dict or
                type(record.get('routes')) not in (list,tuple)):
            return None
        routes=record['routes']
        count+=len(routes)+len(group.actuals_by_slot)
        if count>128 or len(rows)>=16:
            return None
        aliases=tuple(group.actuals_by_slot.items())
        if any(type(k) is not str or type(v) is not str for k,v in aliases):
            return None
        fields=[]
        for rule in routes:
            if type(rule) is not dict:
                return None
            values=(rule.get('category'),rule.get('channel'),rule.get('enabled'),
                    rule.get('include_open'),rule.get('min_angle'),rule.get('max_angle'),rule.get('slot'))
            if (type(values[0]) is not str or type(values[1]) is not str or type(values[2]) is not bool or
                type(values[3]) not in (bool,type(None)) or type(values[6]) not in (str,type(None)) or
                type(values[4]) not in (int,float,type(None)) or type(values[5]) not in (int,float,type(None))):
                return None
            if values[0]=='normal_angle':
                fields.append((values,repr(values[4]),repr(values[5])))
            else:
                fields.append(values)
        rows.append((group.id,record['group'],group.object_partition,aliases,tuple(fields)))
    return (tuple(rows),predicates is not None,'object_parent' in (predicates or {}),
            'object_open' in (predicates or {}))


def _profiles(router,groups,predicates,owner):
    # One entry, discarded with the detached frame. Validation precedes
    # publication. Per-mesh membership and all output gates remain dynamic.
    key=_profile_key(groups,predicates) if owner is not None else None
    if key is not None and owner.profile is not None and key==owner.profile[0]:
        return owner.profile[1]
    profiles=router._edge_profiles(groups,predicates)
    if key is not None:
        owner.profile=key,profiles
    return profiles


def gather_author(router, membership, mesh, groups, wires, predicates, visibility, checkpoint, owner=None):
    data = _AuthorRows()
    profiles = _profiles(router,groups,predicates,owner)
    names = np.asarray(mesh.face_material_names)
    angles = predicates['normal_angle'].dtype.type if predicates is not None else float
    for index, group in enumerate(groups):
        if checkpoint is not None:
            checkpoint()
        whole, face = membership(mesh.name, names, group, mesh.selector_meta)
        face = None if whole or face is None or not np.any(face) else np.ascontiguousarray(face, np.bool_)
        start = len(data.rules)
        mode = LEGACY
        record = wires.get(group.id)
        if whole or face is not None:
            if index in profiles:
                mode = EXPLICIT
                data.explicit(router, index, group, profiles[index], visibility, angles)
            elif record is not None and record.enabled:
                mode = WIRE
                data.wire(router, index, group, record, visibility)
            else:
                data.legacy(router, index, group, visibility)
        data.membership.append(face)
        data.groups.append(Group(pointer(face), start, len(data.rules), mode, whole))
    return data


class Router:
    def __init__(self, pencil, dll, metrics, workers, request_token):
        router = pencil('source_routes')
        self.router, self.baseline = router, router.select_routes
        self.membership = pencil('selector_bindings').route_membership
        self.cancelled = pencil('phase_jobs').PhaseCancelled
        abi = dll.toon_author_route_abi
        abi.argtypes, abi.restype = [], ct.c_uint32
        if abi() != 1:
            raise RuntimeError('Unknown native author route ABI')
        self.job, self.release = dll.toon_author_route_job, dll.toon_author_route_release
        self.job.argtypes, self.job.restype = [ct.POINTER(Input), P, ct.POINTER(View)], P
        self.release.argtypes, self.release.restype = [P], None
        self.sparse_job = getattr(dll, 'toon_author_route_sparse_job', None)
        if self.sparse_job is not None:
            self.sparse_job.argtypes, self.sparse_job.restype = self.job.argtypes, P
            self.sparse_lease = LeaseFactory(dll, 'toon_author_route_release')
        if type(workers) is not int or not 1 <= workers <= 24:
            raise ValueError('Unsupported native author route workers')
        self.workers, self.request_token = workers, request_token
        self.metrics = metrics
        self.prepared_inputs = PreparedInputs(router, metrics)
        metrics.update(author_route_job_calls=0, author_route_job_fallbacks=0, author_route_job_sources=0,
                       author_route_job_selections=0, author_route_job_sparse_bytes=0,
                       author_route_selected_only=0, author_route_empty_selected=0,
                       author_route_dense_bytes_avoided=0, author_route_sparse_borrowed_bytes=0,
                       author_route_job_prepare_seconds=0., author_route_job_native_seconds=0.,
                       author_route_job_publish_seconds=0.)

    def _publish(self, view, packed, edge_count, checkpoint, *, lease=None):
        def sparse_column(address, scalar, count):
            if lease is None:
                return detached(address, scalar, count)
            return lease.array(address, scalar, (count,))

        offsets = sparse_column(view.offsets, I, len(packed.keys)+1)
        columns = (sparse_column(view.ids, I, view.rows), sparse_column(view.selected_sides, ct.c_int8, view.rows),
                   sparse_column(view.selected_kinds, ct.c_int8, view.rows), sparse_column(view.bits, ct.c_uint16, view.rows))
        results = []
        for i, key in enumerate(packed.keys):
            if checkpoint is not None and (i & 15) == 0:
                checkpoint()
            selected = slice(offsets[i], offsets[i+1])
            if selected.start == selected.stop:
                continue
            _, group, slot, actual, _ = key
            self.router._need(type(actual) is str and bool(actual), 'missing exact actual for ' + group + '/' + slot)
            results.append(self.router.SourceSelection(*key, *(column[selected] for column in columns)))
        self.metrics['author_route_job_sparse_bytes'] += sum(column.nbytes for column in (*columns, offsets))
        if lease is not None:
            self.metrics['author_route_sparse_borrowed_bytes'] += sum(column.nbytes for column in columns)
        if _selection_only.get():
            self.metrics['author_route_selected_only'] += 1
            self.metrics['author_route_dense_bytes_avoided'] += edge_count * 6
            return SelectedRoutes(tuple(results))
        kind_gate = detached(view.kinds, ct.c_int8, edge_count)
        owner = detached(view.owners, ct.c_int32, edge_count)
        sides = detached(view.sides, ct.c_int8, edge_count)
        return self.router.SelectionResult(kind_gate, owner, sides, tuple(results))

    def select_routes(self, mesh, groups, wires, *, source_categories=('selected', 'smoothing'),
                      include_open=True, visibility='BOTH', checkpoint=None, stats=None, certificate=None):
        router = self.router

        def fallback():
            self.metrics['author_route_job_fallbacks'] += 1
            if stats is not None:
                stats['fallback_routes'] += 1
            return self.baseline(mesh, groups, wires, source_categories=source_categories,
                                 include_open=include_open, visibility=visibility, checkpoint=checkpoint)

        for record in wires:
            router._bool(record.enabled, 'wire.enabled')
        if not any(record.enabled for record in wires) and not any(router._edge_enabled(group) for group in groups):
            return None
        if not 1 <= len(groups) <= 64 or len(mesh.raw_kinds) > 2_000_000:
            return fallback()
        router._bool(include_open, 'include_open')
        router._need(visibility in router.CHANNELS + ('BOTH',), 'invalid visibility')
        started = perf_counter()
        wire_groups, predicates, input_entry = self.prepared_inputs.validate(router, mesh, groups, wires, certificate)
        if predicates is not None and predicates['normal_angle'].dtype.itemsize not in (2, 4, 8):
            return fallback()
        owner=self.prepared_inputs.profile_owner(mesh) if input_entry is not None and _selection_only.get() else None
        data = gather_author(router, self.membership, mesh, groups, wire_groups, predicates, visibility, checkpoint, owner)
        if len(data.outputs) > 4096 or max(len(data.rules), len(data.indices)) > 8192:
            return fallback()
        if _selection_only.get() and not data.outputs:
            # Groups with disabled output can participate in ownership. With
            # no consumers for any of those groups there are no rows to route.
            if checkpoint is not None:
                checkpoint()
            self.metrics['author_route_job_prepare_seconds'] += perf_counter()-started
            self.metrics['author_route_empty_selected'] += 1
            return SelectedRoutes(())

        enabled_kinds = 30
        if 'smoothing' not in source_categories:
            enabled_kinds &= ~(1 << 3)
        if 'selected' not in source_categories:
            enabled_kinds &= ~((1 << 1) | (1 << 2) | (1 << 4))
        if not include_open:
            enabled_kinds &= ~(1 << 2)
        columns = self.prepared_inputs.columns(mesh, predicates, input_entry)
        descriptors = ((Group*len(data.groups))(*data.groups), (Rule*len(data.rules))(*data.rules),
                       (I32*len(data.indices))(*data.indices), (Output*len(data.outputs))(*data.outputs))
        native = Input(*map(pointer, (*columns, *descriptors)), len(mesh.raw_kinds), len(mesh.facing),
                       mesh.original_edge_count, len(data.groups), len(data.rules), len(data.indices),
                       len(data.outputs), enabled_kinds, self.workers)
        self.metrics['author_route_job_prepare_seconds'] += perf_counter()-started
        if checkpoint is not None:
            checkpoint()
        view = View()
        started = perf_counter()
        sparse = _selection_only.get() and self.sparse_job is not None
        submit = self.sparse_job if sparse else self.job
        handle = submit(ct.byref(native), self.request_token(), ct.byref(view))
        native_seconds = perf_counter()-started
        if not handle:
            self.metrics['author_route_job_native_seconds'] += native_seconds
            if view.status == -1:
                raise self.cancelled('Native author route job cancelled')
            return fallback()
        try:
            self.metrics['author_route_job_native_seconds'] += native_seconds
            started = perf_counter()
            if checkpoint is not None:
                checkpoint()
            lease = None
            if sparse and view.rows:
                lease = self.sparse_lease(handle)
                handle = None
            output = self._publish(view, data, len(mesh.raw_kinds), checkpoint, lease=lease)
            self.metrics['author_route_job_publish_seconds'] += perf_counter()-started
            self.metrics['author_route_job_calls'] += 1
            self.metrics['author_route_job_sources'] += view.rows
            self.metrics['author_route_job_selections'] += len(output.selections)
            if stats is not None:
                stats['route_calls'] += 1
            return output
        finally:
            if handle is not None:
                self.release(handle)


def install(pencil, dll, stack, metrics, *, workers=8, cancel_address=None, request_cancel_address=None):
    """Bind both default and explicitly routed production consumers."""
    def request_token():
        return request_cancel_address(cancel_address) if request_cancel_address is not None else cancel_address

    router = Router(pencil, dll, metrics, workers, request_token)
    native = pencil('native_routed')

    def explicit(backend, mesh, groups, wires, **options):
        return router.select_routes(mesh, groups, wires, **options, stats=backend.stats,
                                    certificate=backend.certificate)

    stack.enter_context(patch.object(router.router, 'select_routes', router.select_routes))
    stack.enter_context(patch.object(native.Native, 'route', explicit))
    return router

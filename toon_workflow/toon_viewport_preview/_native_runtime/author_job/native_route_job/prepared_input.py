# SPDX-License-Identifier: GPL-3.0-or-later
"""Retain native route columns only during one detached viewport chain phase."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import MethodType

import numpy as np


_CAPACITY = 32 * 1024 ** 2
_PREDICATES = ('silhouette', 'smoothing', 'material', 'selected', 'object_parent', 'object_open', 'normal_angle')


def pack_columns(mesh, predicates):
    columns = tuple(np.ascontiguousarray(value, dtype) for value, dtype in (
        (mesh.counts, np.int64), (mesh.faces0, np.int64), (mesh.faces1, np.int64),
        (mesh.raw_kinds, np.int8), (mesh.facing, np.bool_)))
    return columns + tuple(None if (value := (predicates or {}).get(name)) is None else np.ascontiguousarray(
        value, np.float64 if name == 'normal_angle' else np.bool_) for name in _PREDICATES)


def copied_bytes(mesh, predicates, columns):
    inputs = (mesh.counts, mesh.faces0, mesh.faces1, mesh.raw_kinds, mesh.facing,
              *((predicates or {}).get(name) for name in _PREDICATES))
    return sum(column.nbytes for source, column in zip(inputs, columns, strict=True)
               if column is not None and not np.shares_memory(source, column))


@dataclass(slots=True)
class _Entry:
    mesh: object
    predicates: dict | None
    columns: tuple | None = None
    certificate: object = None


@dataclass(slots=True)
class _Phase:
    meshes: dict
    copied_bytes: int = 0


class _DetachedPhase(_Phase):
    __slots__ = ('profile',)

    def __init__(self, meshes):
        super().__init__(meshes)
        self.profile = None


class PreparedInputs:
    def __init__(self, router, metrics, *, capacity=_CAPACITY):
        self.enabled = False
        self._validate_plan = getattr(router, '_validate_route_plan', None)
        self._phase = ContextVar('toon_viewport_prepared_route_inputs', default=None)
        self._authorized = ContextVar('toon_authorized_detached_route_mesh', default=None)
        self._metrics = metrics
        self._capacity = capacity
        metrics.update(author_route_detached_scopes=0, author_route_input_scopes=0, author_route_input_builds=0, author_route_input_hits=0,
                       author_route_input_pack_builds=0, author_route_input_pack_hits=0,
                       author_route_input_pack_declines=0, author_route_input_copied_bytes_peak=0)

    @contextmanager
    def phase_scope(self):
        if not self.enabled or self._validate_plan is None:
            yield
            return
        state = _Phase({})
        token = self._phase.set(state)
        self._metrics['author_route_input_scopes'] += 1
        try:
            yield
        finally:
            state.meshes.clear()
            self._phase.reset(token)

    def detached_state(self):
        if self._validate_plan is None:
            return None
        self._metrics['author_route_detached_scopes'] += 1
        return _DetachedPhase({})

    @contextmanager
    def detached_mesh_scope(self, state, mesh):
        authorization = self._authorized.set(mesh)
        token = self._phase.set(state)
        try:
            yield
        finally:
            self._phase.reset(token)
            self._authorized.reset(authorization)

    def profile_owner(self,mesh):
        state=self._phase.get()
        return state if (isinstance(state,_DetachedPhase) and self._authorized.get() is mesh
                         and state.copied_bytes+262144<=self._capacity) else None

    def validate(self, router, mesh, groups, wires, certificate):
        state = self._phase.get()
        key = id(mesh)
        if isinstance(state, _DetachedPhase):
            # Only the exact mesh selected by the detached source producer may
            # skip a repeated mesh check. Other routes use their regular path.
            if self._authorized.get() is not mesh:
                state = None
            elif certificate is None:
                key = (key, None)
            elif type(certificate) is MethodType:
                # Keeping the method alive also keeps its owner and function
                # identities valid for the lifetime of the retained columns.
                key = (key, id(certificate.__self__), id(certificate.__func__))
            else:
                state = None
        entry = state.meshes.get(key) if state is not None else None
        if entry is not None:
            # This scope runs only on the detached viewport phase, whose
            # same-instance MeshArrays are private read-only inputs to routing.
            wire_groups = self._validate_plan(mesh, groups, wires)
            self._metrics['author_route_input_hits'] += 1
            return wire_groups, entry.predicates, entry
        wire_groups = router._validate(mesh, groups, wires, _certified_strings=certificate)
        predicates = router._predicate_arrays(mesh)
        if state is None:
            return wire_groups, predicates, None
        entry = _Entry(mesh, predicates, certificate=certificate if isinstance(state, _DetachedPhase) else None)
        state.meshes[key] = entry  # The live reference prevents identity recycling.
        self._metrics['author_route_input_builds'] += 1
        return wire_groups, predicates, entry

    def columns(self, mesh, predicates, entry):
        if entry is not None and entry.columns is not None:
            self._metrics['author_route_input_pack_hits'] += 1
            return entry.columns
        columns = pack_columns(mesh, predicates)
        if entry is not None:
            state = self._phase.get()
            size = copied_bytes(mesh, predicates, columns)
            if state.copied_bytes + size <= self._capacity:
                if isinstance(state,_DetachedPhase) and state.copied_bytes+size+262144>self._capacity:
                    state.profile=None
                entry.columns = columns
                state.copied_bytes += size
                metrics = self._metrics
                metrics['author_route_input_pack_builds'] += 1
                metrics['author_route_input_copied_bytes_peak'] = max(
                    metrics['author_route_input_copied_bytes_peak'], state.copied_bytes)
            else:
                self._metrics['author_route_input_pack_declines'] += 1
        return columns

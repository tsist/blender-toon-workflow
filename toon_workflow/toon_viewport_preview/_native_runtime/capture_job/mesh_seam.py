# SPDX-License-Identifier: GPL-3.0-or-later
"""Offer final numerical spatial columns during one ordinary Mesh attempt."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class SpatialMesh:
    vertices: np.ndarray
    triangles: np.ndarray


class CallbackFailure(Exception):
    """Separate caller failures from host capture errors eligible for retry."""

    def __init__(self, error):
        super().__init__('The spatial Mesh callback failed')
        self.error = error


@dataclass(slots=True)
class _Attempt:
    callback: object
    rollback: object = None
    offered: bool = False


_callback = ContextVar('toon_mesh_spatial_callback', default=None)
_current = ContextVar('toon_mesh_spatial_attempt', default=None)


@contextmanager
def spatial_capture(callback):
    """Install a callback for synchronous capture calls in this context.

    A callback that stages work should return a no-argument rollback. The
    capture calls it if this provisional attempt fails after the handoff.
    """
    token = _callback.set(callback)
    try:
        yield
    finally:
        _callback.reset(token)


@contextmanager
def mesh_attempt(graph):
    callback = _callback.get()
    if callback is None or graph.mode != 'VIEWPORT':
        yield False
        return
    attempt = _Attempt(callback)
    token = _current.set(attempt)
    try:
        yield True
    except BaseException as error:
        if attempt.rollback is not None:
            try:
                attempt.rollback()
            except Exception as rollback_error:
                error.add_note(f'Spatial Mesh rollback failed: {rollback_error!r}')
        raise
    finally:
        _current.reset(token)


def _readonly_column(column, dtype):
    if type(column) is not np.ndarray or column.dtype != dtype or column.ndim != 2 or column.shape[1] != 3:
        raise TypeError('Unexpected final spatial Mesh column')
    owner = column
    while type(owner.base) is np.ndarray:
        owner = owner.base
    if owner.flags.owndata and column.flags.c_contiguous and column.flags.aligned:
        detached = column.view()
    else:
        detached = np.array(column, order='C', copy=True)
    detached.flags.writeable = False
    return detached


def publish_spatial(vertices, triangles):
    attempt = _current.get()
    if attempt is None:
        return
    if attempt.offered:
        raise CallbackFailure(RuntimeError('A Mesh attempt already offered spatial columns'))
    attempt.offered = True
    try:
        packet = SpatialMesh(_readonly_column(vertices, np.float32), _readonly_column(triangles, np.int32))
        rollback = attempt.callback(packet)
        if rollback is not None and not callable(rollback):
            raise TypeError('A spatial Mesh rollback must be callable')
        attempt.rollback = rollback
    except Exception as error:
        raise CallbackFailure(error) from error

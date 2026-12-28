# SPDX-License-Identifier: GPL-3.0-or-later
"""Select one authoritative copy in one explicitly identified Line capture."""

from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
from unittest.mock import patch


_single = ContextVar('toon_one_shot_authoritative_copy', default=False)


@contextmanager
def capture_scope(*, enabled=True):
    token = _single.set(enabled)
    try:
        yield
    finally:
        _single.reset(token)


def capture_once(capture, graph, *, connectivity_cache=None, enabled=True):
    """Scope only synchronous capture, never the enclosing render or draw job."""
    with capture_scope(enabled=enabled and connectivity_cache is None):
        return capture(graph, connectivity_cache=connectivity_cache)


_camera_job = ContextVar("toon_camera_authoritative_copy", default=False)


def camera_capture(capture, graph, connectivity_cache):
    """Always take the complete evaluated copy, once per instance per frame.

    No certificate or borrowed geometry is shared. The ordinary connectivity
    cache still compares the full input columns before each reuse.
    """
    token = _camera_job.set(True)
    try:
        return capture(graph, connectivity_cache=connectivity_cache)
    finally:
        _camera_job.reset(token)


def wrap(authority, constructor, guarded):
    ledger = dict(copies=0, failures=0, copy_seconds=0.0)
    authority.metrics['capture_one_shot'] = ledger

    def run(row, obj, graph, **options):
        if graph.mode != 'RENDER' or (not _camera_job.get() and
                (not _single.get() or options.get('connectivity_cache') is not None)):
            return guarded(row, obj, graph, **options)
        with authority.lock:
            token = authority.borrow.set(False)
            start = perf_counter()
            try:
                constructor(row, obj, graph, **options)
            except BaseException:
                ledger['failures'] += 1
                raise
            else:
                authority._record('copied')
                ledger['copies'] += 1
            finally:
                authority.borrow.reset(token)
                ledger['copy_seconds'] += perf_counter()-start

    return run


@contextmanager
def during_registration(authority_type):
    """Bind the optional one-shot wrapper while the candidate owns its install."""
    standard = authority_type.wrap

    def make(authority, constructor):
        return wrap(authority, constructor, standard(authority, constructor))

    with patch.object(authority_type, 'wrap', make):
        yield

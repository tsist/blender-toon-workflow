# SPDX-License-Identifier: GPL-3.0-or-later
"""One capture's detached per-mesh jobs on a shared executor."""

from concurrent.futures import CancelledError
from dataclasses import dataclass
from threading import Lock, get_ident
from time import perf_counter_ns


@dataclass(slots=True)
class _Entry:
    row: dict
    future: object = None


class Batch:
    """Submit ready meshes in capture order and keep results for base/merge reads.

    The caller owns the executor and passes immutable, detached rows. Cancel
    invalidates every result immediately. A running prepare call can finish in
    the background if its interface cannot observe cancellation internally.
    """

    def __init__(self, executor, prepare):
        self._executor = executor
        self._prepare = prepare
        self._lock = Lock()
        self._entries = {}
        self._records = {}
        self._cancelled_ns = None
        self._exception_count = 0

    @property
    def profile(self):
        """Return timestamps from one monotonic clock with no live job references."""
        with self._lock:
            rows = [{**record, 'consumed_ns': list(record['consumed_ns'])}
                    for record in self._records.values()]
            return dict(clock='perf_counter_ns', cancelled_ns=self._cancelled_ns,
                        exception_count=self._exception_count, meshes=rows)

    def _failure(self, record, error):
        self._exception_count += 1
        record['state'] = 'failed'
        record['error'] = type(error).__name__

    def submit(self, row, ordinal):
        with self._lock:
            if self._cancelled_ns is not None or ordinal in self._records:
                return
            entry = _Entry(row)
            self._entries[ordinal] = entry
            record = dict(ordinal=ordinal, submitted_ns=perf_counter_ns(), started_ns=None,
                          ended_ns=None, consumed_ns=[], state='queued', error=None)
            self._records[ordinal] = record

        # An executor may enter the callable immediately. Do not hold our
        # internal lock while handing it work.
        try:
            future = self._executor.submit(self._run, ordinal)
        except Exception as error:
            with self._lock:
                if self._entries.get(ordinal) is entry:
                    self._entries.pop(ordinal)
                    record['ended_ns'] = perf_counter_ns()
                    self._failure(record, error)
            return

        with self._lock:
            if self._entries.get(ordinal) is entry:
                entry.future = future
                return
        future.cancel()

    def _run(self, ordinal):
        with self._lock:
            entry = self._entries.get(ordinal)
            if entry is None:
                return None
            row = entry.row
            record = self._records[ordinal]
            record['started_ns'] = perf_counter_ns()
            record['worker_thread'] = get_ident()
            record['state'] = 'running'

        try:
            value = self._prepare(row, ordinal)
        except CancelledError:
            value = None
        except Exception as error:
            with self._lock:
                record['ended_ns'] = perf_counter_ns()
                self._failure(record, error)
                if self._entries.get(ordinal) is entry:
                    self._entries.pop(ordinal)
            return None
        finally:
            del row

        with self._lock:
            record['ended_ns'] = perf_counter_ns()
            if self._cancelled_ns is not None:
                record['state'] = 'cancelled'
                return None
            if value is None:
                record['state'] = 'declined'
                self._entries.pop(ordinal, None)
            else:
                record['state'] = 'prepared'
                topology = value.get('_triangle_topology') if isinstance(value, dict) else None
                record['native_winding'] = bool(topology and topology.get('_native_winding'))
            return value

    def pending_entry(self, ordinal):
        with self._lock:
            return self._cancelled_ns is None and ordinal in self._entries

    def get(self, row, ordinal):
        with self._lock:
            entry = self._entries.get(ordinal)
            if entry is None or entry.row is not row or entry.future is None:
                return None
            future = entry.future
        try:
            value = future.result()
        except CancelledError:
            return None

        with self._lock:
            if self._entries.get(ordinal) is not entry:
                return None
            record = self._records[ordinal]
            record['consumed_ns'].append(perf_counter_ns())
            return value

    def cancel(self):
        with self._lock:
            if self._cancelled_ns is not None:
                return
            self._cancelled_ns = perf_counter_ns()
            entries, self._entries = self._entries, {}
            for record in self._records.values():
                if record['state'] == 'queued':
                    record['state'] = 'cancelled'
                    record['ended_ns'] = self._cancelled_ns

        for entry in entries.values():
            if entry.future is not None:
                entry.future.cancel()

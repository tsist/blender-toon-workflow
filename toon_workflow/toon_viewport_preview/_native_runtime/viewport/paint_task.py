# SPDX-License-Identifier: GPL-3.0-or-later
"""A request-owned material task that joins before styling reads the output."""

from concurrent.futures import wait
from threading import Event
from time import perf_counter_ns


class PaintTask:
    def __init__(self, executor, revision, frame, parts, cancelled):
        self.stop = Event()
        self.parts = parts
        self.future = executor.submit(self._prepare, revision, frame, cancelled)

    def _prepare(self, revision, frame, cancelled):
        def checkpoint():
            if self.stop.is_set():
                raise cancelled('Viewport material preparation cancelled')

        self.parts['paint_async_start_ns'] = perf_counter_ns()
        palette_metrics = {}
        prepared, reused = revision.prepare(frame.geometry, frame.settings, checkpoint, palette_metrics)
        self.parts['paint_plan_reused'] = reused
        self.parts['paint_visibility_occluder_passes'] = palette_metrics['frame_plan_occluder_passes']
        self.parts['paint_async_end_ns'] = perf_counter_ns()
        return prepared

    def finish(self, await_worker, checkpoint):
        self.parts['paint_async_join_ns'] = perf_counter_ns()
        return await_worker(self.future, checkpoint)

    def close(self):
        self.stop.set()
        self.future.cancel()
        if not self.future.done():
            wait((self.future,))

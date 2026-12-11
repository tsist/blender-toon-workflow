"""Supplement a settle callback with a short-lived per-window WM event timer."""

from contextlib import contextmanager
from dataclasses import dataclass
from threading import current_thread, main_thread


@dataclass(slots=True)
class _Deadline:
    dispatch: object
    manager_id: int = 0
    timer: object = None


class WindowDeadline:
    """One native wake lease per settle callback, with the app timer as owner."""

    def __init__(self, app_timers, clock, managers):
        self._assert_main()
        self._app = app_timers
        self._clock = clock
        self._managers = managers
        self._target = None
        self._deadlines = {}
        self._counters = dict(native_armed=0, native_released=0, native_unavailable=0,
                              manager_gone=0, native_already_gone=0, native_ticks_observed=0)

    @staticmethod
    def _assert_main():
        if current_thread() is not main_thread():
            raise RuntimeError('Viewport window deadlines are main-thread only')

    @contextmanager
    def for_window(self, window_id):
        self._assert_main()
        previous, self._target = self._target, window_id
        try:
            yield
        finally:
            self._target = previous

    def _attach(self, deadline, interval):
        if self._target:
            try:
                for manager in self._managers():
                    for window in manager.windows:
                        if window.as_pointer() == self._target:
                            manager_id = manager.as_pointer()
                            timer = manager.event_timer_add(max(.001, interval), window=window)
                            if timer is not None:
                                deadline.manager_id, deadline.timer = manager_id, timer
                                self._counters['native_armed'] += 1
                                return
                            break
            except (ReferenceError, RuntimeError, ValueError):
                pass
        self._counters['native_unavailable'] += 1

    def _remove(self, deadline, *, sample=False):
        timer, deadline.timer = deadline.timer, None
        if timer is None:
            return
        try:
            manager = next((item for item in self._managers() if item.as_pointer() == deadline.manager_id), None)
            if manager is None:
                self._counters['manager_gone'] += 1
                return
            if sample:
                try:
                    if timer.time_duration > 0.:
                        self._counters['native_ticks_observed'] += 1
                except (AttributeError, ReferenceError, RuntimeError):
                    pass
            manager.event_timer_remove(timer)
            self._counters['native_released'] += 1
        except (ReferenceError, RuntimeError, ValueError):
            # Blender owns the WM handle and can destroy it when a window closes.
            self._counters['native_already_gone'] += 1

    def register(self, callback, *, first_interval, persistent):
        self._assert_main()
        if persistent or callback in self._deadlines:
            raise ValueError('Expected a new, non-persistent settle callback')
        due = self._clock() + first_interval

        def dispatch():
            if self._deadlines.get(callback) is not deadline:
                return None
            self._assert_main()
            keep = False
            try:
                delay = callback()
                keep = delay is not None
                return delay
            finally:
                if not keep:
                    self._deadlines.pop(callback, None)
                    self._remove(deadline, sample=True)

        deadline = _Deadline(dispatch)
        self._deadlines[callback] = deadline
        try:
            self._attach(deadline, first_interval)
            self._app.register(dispatch, first_interval=max(0., due - self._clock()), persistent=False)
        except BaseException:
            self._deadlines.pop(callback, None)
            self._remove(deadline)
            raise

    def is_registered(self, callback):
        return callback in self._deadlines

    def unregister(self, callback):
        self._assert_main()
        deadline = self._deadlines.pop(callback)
        try:
            if self._app.is_registered(deadline.dispatch):
                self._app.unregister(deadline.dispatch)
        finally:
            self._remove(deadline)

    def close(self):
        self._assert_main()
        for callback in tuple(self._deadlines):
            self.unregister(callback)

    def report(self):
        return dict(self._counters, pending=len(self._deadlines),
                    native_pending=sum(item.timer is not None for item in self._deadlines.values()))


def make_wakeup(controller_type, app_timers, clock, resolve, managers):
    """Bind the existing ReleaseWakeup to an optional native wake lease."""
    timers = WindowDeadline(app_timers, clock, managers)

    class NativeWakeup(controller_type):
        def arm(self, state, target, reset_epoch, deadline):
            with timers.for_window(target[0]):
                return super().arm(state, target, reset_epoch, deadline)

        def close(self):
            try:
                return super().close()
            finally:
                timers.close()

        def report(self):
            return dict(super().report(), window_deadline=timers.report())

    return NativeWakeup(timers, clock, resolve)

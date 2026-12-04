# SPDX-License-Identifier: GPL-3.0-or-later
"""Publish detached mesh rows to one optional early World in capture order."""

from threading import Lock


class OrderedWorld:
    """Own all World confirmation and close calls for one capture request."""

    def __init__(self, world):
        self._lock = Lock()
        self._world = world
        self._count = getattr(world, '_count', None)
        self._pending = {}
        self._next = 0
        self._failure = None

    @property
    def world(self):
        """Read after joining the capture workers. This does not extend its lifetime."""
        with self._lock:
            return self._current_locked()

    @property
    def failure(self):
        with self._lock:
            return self._failure

    def publish(self, mesh, ordinal):
        """Accept one detached row, buffering it until earlier rows arrive."""
        with self._lock:
            world = self._current_locked()
            if world is None:
                return False
            if type(ordinal) is not int or ordinal < 0 or (self._count is not None and ordinal >= self._count):
                self._close_locked('invalid ordinal')
                return False
            if ordinal < self._next or ordinal in self._pending:
                self._close_locked('duplicate ordinal')
                return False
            self._pending[ordinal] = mesh
            while self._next in self._pending:
                index = self._next
                row = self._pending.pop(index)
                try:
                    world.confirm(row, index)
                except Exception as error:
                    self._close_locked(f'confirm: {type(error).__name__}')
                    return False
                if self._current_locked() is None:
                    return False
                self._next += 1
            return True

    def close(self):
        """Stop accepting work and cancel the optional World exactly once here."""
        with self._lock:
            self._close_locked()

    def _current_locked(self):
        world = self._world
        if world is not None and getattr(world, '_closed', False):
            self._close_locked('World stopped before publication')
            return None
        return world

    def _close_locked(self, failure=None):
        world, self._world = self._world, None
        self._pending.clear()
        if failure is not None:
            self._failure = failure
        if world is not None:
            try:
                world.close()
            except Exception as error:
                close_failure = f'close: {type(error).__name__}'
                self._failure = f'{self._failure}, {close_failure}' if self._failure else close_failure

# SPDX-License-Identifier: GPL-3.0-or-later
"""Give each latest-view operation its own native cancellation lifetime."""

from contextvars import ContextVar
from threading import Lock

from ...lifecycle.native_scope import Cancellation


_address = ContextVar('toon_view_request_cancel_address', default=None)


def native_cancel_address(fallback=None):
    """Resolve at the native call site so resident jobs share only their own token."""
    address = _address.get()
    return fallback if address is None else address


class RequestPool:
    def __init__(self, dll, cancelled_error):
        self._dll = dll
        self._cancelled_error = cancelled_error
        self._lock = Lock()
        self._requests = set()
        self._closed = False

    def create(self):
        with self._lock:
            if self._closed:
                raise self._cancelled_error('Native view request admission is closed')
            request = RequestToken(self, Cancellation(self._dll), self._cancelled_error)
            self._requests.add(request)
            return request

    def _forget(self, request):
        with self._lock:
            self._requests.remove(request)

    @property
    def outstanding(self):
        with self._lock:
            return len(self._requests)

    def cancel_outstanding(self):
        """Signal work before a scheduler drain, retaining admission for future views."""
        with self._lock:
            requests = tuple(self._requests)
        for request in requests:
            request.cancel()

    def close_admission(self):
        with self._lock:
            self._closed = True
        self.cancel_outstanding()


class RequestToken:
    def __init__(self, pool, token, cancelled_error):
        self._pool = pool
        self._token = token
        self._cancelled_error = cancelled_error
        self._lock = Lock()
        self._running = False
        self._closed = False

    def cancel(self):
        """Signal running work, or retire a ticket the scheduler never started."""
        with self._lock:
            if self._closed:
                return False
            # If run() already owns the pointer, it releases it after returning
            # from every native call and unwinding the operation's continuations.
            self._token.cancel()
            if self._running:
                return True
            self._closed = True
        self._release()
        return True

    def run(self, operation, *args, **kwargs):
        with self._lock:
            if self._closed or self._running:
                raise self._cancelled_error('Native view request no longer owns a worker')
            self._running = True
            address = self._token.address
        bound = _address.set(address)
        try:
            return operation(*args, **kwargs)
        finally:
            _address.reset(bound)
            with self._lock:
                self._closed = True
                self._running = False
            self._release()

    def _release(self):
        try:
            self._token.close()
        finally:
            self._pool._forget(self)

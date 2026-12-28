# SPDX-License-Identifier: GPL-3.0-or-later
"""Own exactly one Windows loader reference and guard its native entry points."""

from _ctypes import FreeLibrary
from collections import Counter
import ctypes as ct
from threading import Condition, Lock, get_ident


class ScopeClosed(RuntimeError):
    """A callable from an expired native prototype scope was retained."""


_CLOSE_FOR = {
    'core_cancel_create': 'core_cancel_free',
    'grid_create': 'grid_close',
    'toon_intersection_create': 'toon_intersection_close',
    'toon_outline_visibility_create': 'toon_outline_visibility_destroy',
    'toon_outline_topology_build': 'toon_outline_topology_free',
    'toon_object_connectivity_open': 'toon_object_connectivity_close',
    'toon_object_connectivity_acquire': 'toon_object_connectivity_release',
    'toon_object_frame_coverage': 'toon_object_frame_release',
    'toon_object_frame_coverage_exact': 'toon_object_frame_release',
}
_CLOSE_EXPORTS = frozenset(_CLOSE_FOR.values())
_CANCEL_FOR = {
    'toon_intersection_close': 'toon_intersection_cancel',
    'toon_outline_visibility_destroy': 'toon_outline_visibility_cancel',
}


class _Export:
    __slots__ = ('_library', '_name', '_function')

    def __init__(self, library, name, function):
        self._library = library
        self._name = name
        self._function = function

    @property
    def argtypes(self):
        return self._function.argtypes

    @argtypes.setter
    def argtypes(self, value):
        self._function.argtypes = value

    @property
    def restype(self):
        return self._function.restype

    @restype.setter
    def restype(self, value):
        self._function.restype = value

    def __call__(self, *args):
        return self._library._call(self._name, self._function, args)


class NativeLibrary(ct.CDLL):
    """A ctypes-compatible lookup surface with scoped callable exports."""

    def __init__(self, path):
        self._owner = get_ident()
        self._condition = Condition()
        self._active = Counter()
        self._handles = {}
        self._state = 'open'
        self._pending_cleanup = None
        super().__init__(str(path), winmode=0x800)


    def text_comparator(self):
        if get_ident()!=self._owner:raise ScopeClosed('Text comparison on non-owner')
        with self._condition:
            self._admit(self._owner)
            native=super().__getitem__('toon_text_match_53')
            identical=ct.PYFUNCTYPE(ct.c_int,ct.c_void_p,ct.c_char_p,ct.c_size_t)(
                ct.cast(native,ct.c_void_p).value)
        def read_first(text,raw,line_type):
            line=text.lines[0]
            if type(line) is not line_type or line.id_data!=text:return -1
            # No capture, future, sleep or allocation of additional Blender data.
            # Only this one GIL-held function can see an RNA pointer.
            return identical(line.as_pointer(),raw,len(raw))
        def compare(text,raw,line_type):
            if get_ident()!=self._owner or type(raw) is not bytes:return -1
            return self._call('toon_text_match_53',read_first,(text,raw,line_type))
        return compare

    def _admit(self, caller):
        if self._state == 'closed' or (self._state == 'quiesced' and caller != self._owner):
            raise ScopeClosed('The Toon native library scope has closed')

    def __getitem__(self, name):
        with self._condition:
            self._admit(get_ident())
            return _Export(self, name, super().__getitem__(name))

    def _call(self, name, function, args):
        caller = get_ident()
        with self._condition:
            self._admit(caller)
            if name in _CLOSE_EXPORTS and args:
                value = args[0].value if isinstance(args[0], ct.c_void_p) else args[0]
                # Native allocations from this wrapper belong to the scope.
                # A repeated release can occur in cancelled cleanup handlers.
                if self._handles.pop((name, value), None) is None:
                    return None
            self._active[caller] += 1
        result = None
        try:
            result = function(*args)
            return result
        finally:
            finish = None
            with self._condition:
                destructor = _CLOSE_FOR.get(name)
                if destructor and result:
                    self._handles[(destructor, result)] = True
                self._active[caller] -= 1
                if not self._active[caller]:
                    del self._active[caller]
                    if caller == self._owner:
                        finish, self._pending_cleanup = self._pending_cleanup, None
                if not self._active:
                    self._condition.notify_all()
            if finish is not None:
                finish()

    def finish_on_owner(self, cleanup):
        """Defer reentrant retirement until the owning native callback returns."""
        if get_ident() != self._owner:
            raise RuntimeError('The Toon native scope must close on its owning thread')
        with self._condition:
            if self._active.get(self._owner):
                if self._pending_cleanup is not None:
                    raise RuntimeError('The Toon native scope is already scheduled to close')
                self._pending_cleanup = cleanup
                return
        cleanup()

    def cancel_owned_jobs(self):
        """Signal allocated intersection/BVH jobs before joining their owners."""
        with self._condition:
            if self._state != 'open':
                return
            for destructor, address in self._handles:
                name = _CANCEL_FOR.get(destructor)
                if name:
                    function = super().__getitem__(name)
                    function.argtypes = [ct.c_void_p]
                    function.restype = None
                    # Hold the lock across the small atomic native setter so
                    # no concurrent destructor can remove or free this handle.
                    function(address)

    def quiesce(self):
        """Close call admission, retaining native access for owning cleanup."""
        if get_ident() != self._owner:
            raise RuntimeError('The Toon native scope must close on its owning thread')
        with self._condition:
            if self._state == 'closed':
                return
            if self._active.get(self._owner):
                raise RuntimeError('The Toon native scope cannot close from its own native callback')
            self._state = 'quiesced'
            self._condition.wait_for(lambda: not self._active)

    def close(self):
        self.quiesce()
        with self._condition:
            if self._state == 'closed':
                return
            # Normal hook restoration closes its owners explicitly. Also
            # dispose any allocated handle from an abandoned prior request.
            for (name, address) in reversed(self._handles):
                function = super().__getitem__(name)
                function.argtypes = [ct.c_void_p]
                function.restype = None
                function(address)
            self._handles.clear()
            handle = self._handle
            self._state = 'closed'
            self._handle = 0
            FreeLibrary(handle)


class Cancellation:
    """Latch requests against live token ownership, including during teardown."""

    def __init__(self, dll):
        create, signal, release = dll.core_cancel_create, dll.core_cancel_set, dll.core_cancel_free
        create.argtypes, create.restype = [], ct.c_void_p
        signal.argtypes, signal.restype = [ct.c_void_p], None
        release.argtypes, release.restype = [ct.c_void_p], None
        self._signal, self._release = signal, release
        self._lock = Lock()
        self._address = create()
        if not self._address:
            raise MemoryError('Could not allocate native token')

    @property
    def address(self):
        return self._address

    def cancel(self):
        with self._lock:
            if self._address is None:
                return False
            try:
                self._signal(self._address)
            except ScopeClosed:
                return False
            return True

    def close(self):
        with self._lock:
            address = self._address
            if address is not None:
                self._address = None
                self._release(address)

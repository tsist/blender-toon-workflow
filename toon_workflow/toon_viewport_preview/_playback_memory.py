# SPDX-License-Identifier: GPL-3.0-or-later
"""Read host physical memory before admitting native Mesh copies."""

import os


GIB = 1024 ** 3


def physical_memory():
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', wintypes.DWORD), ('load', wintypes.DWORD),
                        *((field, ctypes.c_uint64) for field in (
                            'total', 'available', 'total_page', 'available_page',
                            'total_virtual', 'available_virtual', 'available_extended'))]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        call = ctypes.WinDLL('kernel32', use_last_error=True).GlobalMemoryStatusEx
        call.argtypes = (ctypes.POINTER(MemoryStatus),)
        call.restype = wintypes.BOOL
        if call(ctypes.byref(status)):
            return int(status.total), int(status.available)
    elif hasattr(os, 'sysconf'):
        try:
            page = os.sysconf('SC_PAGE_SIZE')
            return page * os.sysconf('SC_PHYS_PAGES'), page * os.sysconf('SC_AVPHYS_PAGES')
        except (ValueError, OSError):
            pass
    return None, None


def author_reserve(total):
    """Leave working memory for the author scene and the host's other apps."""
    return 0 if total is None else max(2 * GIB, min(8 * GIB, total // 6))

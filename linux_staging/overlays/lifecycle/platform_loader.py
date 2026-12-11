# SPDX-License-Identifier: GPL-3.0-or-later
"""Host-specific loader operations for one already verified native image."""

import ctypes
import sys
import sysconfig


def platform_tag():
    if sys.platform == 'win32' and sysconfig.get_platform() == 'win-amd64':
        return 'windows-x64'
    if sys.platform == 'linux' and sysconfig.get_platform() == 'linux-x86_64':
        return 'linux-x64'
    raise RuntimeError(f'No Toon native image for {sys.platform}/{sysconfig.get_platform()}')


def open_options():
    if platform_tag() == 'windows-x64':
        return {'winmode': 0x800}  # Preserve LOAD_LIBRARY_SEARCH_SYSTEM32.
    return {'mode': ctypes.RTLD_LOCAL}  # ctypes adds RTLD_NOW on POSIX.


def release_reference(handle):
    """Release our reference; the platform may keep the image mapped."""
    if platform_tag() == 'windows-x64':
        from _ctypes import FreeLibrary as close
    else:
        from _ctypes import dlclose as close
    close(handle)

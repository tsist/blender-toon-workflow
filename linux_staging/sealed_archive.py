# SPDX-License-Identifier: GPL-3.0-or-later
"""Read approved staging members from a kernel write-sealed archive, not the install tree.

Qualification building block only. This does NOT shield a Blender extension that
still imports or opens resources through normal filesystem paths.
"""
import fcntl
from hashlib import file_digest
import os
from pathlib import Path
import platform
import sys
from zipfile import ZipFile

from .build_candidate import STAGES


class ArchiveSnapshot:
    """Immutable per-process input bound to the qualified archive digest."""

    def __init__(self, candidate):
        if sys.platform != 'linux' or platform.machine() != 'x86_64':
            raise RuntimeError('Sealed archive qualification is Linux x86_64 only')
        # Linux x86_64 UAPI: linux/fcntl.h, asm-generic/fcntl.h, linux/memfd.h.
        # Some embedded Python builds omit the names while supporting fcntl().
        required = 0x000f  # SEAL_WRITE | SEAL_GROW | SEAL_SHRINK | SEAL_SEAL
        add_seals = getattr(fcntl, 'F_ADD_SEALS', 1033)
        get_seals = getattr(fcntl, 'F_GET_SEALS', 1034)
        noexec_seal = getattr(os, 'MFD_NOEXEC_SEAL', 0x0008)
        fd = os.memfd_create('toon-staging-archive', os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING | noexec_seal)
        self._image = os.fdopen(fd, 'w+b')
        self._zip = None
        try:
            # The allowlisted ZIP is ~2.3 MiB; do not copy an unbounded or
            # growing input into memory or infer identity from an initial stat.
            remaining = 4 * 1024 * 1024
            with Path(candidate).open('rb') as src:
                while block := src.read(min(65536, remaining + 1)):
                    remaining -= len(block)
                    if remaining < 0:
                        raise ValueError('Archive exceeds qualification budget')
                    self._image.write(block)
            self._image.flush()
            fcntl.fcntl(fd, add_seals, required)
            if fcntl.fcntl(fd, get_seals) & required != required:
                raise RuntimeError('Kernel did not apply the full write-seal set')
            self._image.seek(0)
            if file_digest(self._image, 'sha256').hexdigest() not in STAGES:
                raise ValueError('Sealed image does not match the qualified staging archive')
            self._zip = ZipFile(self._image)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def read(self, member):
        return self._zip.read(member)

    def members(self):
        return tuple(self._zip.namelist())

    def close(self):
        if self._zip is not None:
            self._zip.close()
        self._image.close()

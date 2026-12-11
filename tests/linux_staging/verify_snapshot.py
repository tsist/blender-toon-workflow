# SPDX-License-Identifier: GPL-3.0-or-later
"""Kernel-backed, offline archive qualification. Never enable the add-on."""
from hashlib import sha256
import errno
import json
import os
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from linux_staging.sealed_archive import ArchiveSnapshot

qualified = Path(os.environ['TOON_TEST_STAGE']).read_bytes()
with tempfile.TemporaryDirectory() as td:
    path = Path(td) / 'input.zip'
    path.write_bytes(qualified)
    with ZipFile(path) as z:
        expected = {n: sha256(z.read(n)).hexdigest() for n in z.namelist()}
    with ArchiveSnapshot(path) as held:
        # Replacing/removing the caller's *own test copy* must have no effect.
        path.write_bytes(b'changed')
        path.unlink()
        assert {n: sha256(held.read(n)).hexdigest() for n in held.members()} == expected
        fd = held._image.fileno()  # Test real kernel enforcement, not a read-only Python interface.
        for mutation in (lambda: os.pwrite(fd, b'x', 8), lambda: os.ftruncate(fd, 100),
                         lambda: os.ftruncate(fd, len(qualified) + 100)):
            try:
                mutation()
            except OSError as exc:
                assert exc.errno == errno.EPERM, exc
            else:
                raise AssertionError('Kernel did not enforce the seal')
        # Check again after the denied writes.
        assert {n: sha256(held.read(n)).hexdigest() for n in held.members()} == expected
    for raw in (qualified + b'x', b'x' * (4 * 1024 * 1024 + 1)):
        path.write_bytes(raw)
        try:
            ArchiveSnapshot(path)
        except ValueError:
            pass
        else:
            raise AssertionError('Unqualified snapshot accepted')
try:
    import bpy
    host = bpy.app.version_string + '/' + bpy.app.build_hash.decode()
    assert host == '5.3.0/02f0899d78e3'
except ImportError:
    host = 'CPython ' + sys.version.split()[0]
print(json.dumps({'host': host, 'members_read_from_immutable_snapshot': len(expected),
                  'source_replaced_then_unlinked': True, 'kernel_refused_pwrite_grow_shrink': True,
                  'runtime_uses_snapshot': False, 'full_activation': False}))

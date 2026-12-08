# SPDX-License-Identifier: GPL-3.0-or-later
"""Only for a disposable Blender user profile. Never bypass or patch the registration gate."""
import bpy
import json
import os
from pathlib import Path
from zipfile import ZipFile

candidate = Path(os.environ['TOON_TEST_STAGE']).resolve(strict=True)
profile = Path(os.environ['TOON_TEST_PROFILE']).resolve()
repo = bpy.context.preferences.extensions.repos.get('User Default')
assert bpy.app.version[:3] == (5, 3, 0) and bpy.app.build_hash == b'02f0899d78e3'
assert repo and Path(repo.directory).resolve().is_relative_to(profile)
module = 'bl_ext.user_default.toon_workflow'
mode = os.environ['TOON_TEST_MODE']
try:
    if mode == 'install':
        bpy.ops.extensions.package_install_files(filepath=str(candidate), repo=repo.module, enable_on_install=True)
    elif mode == 'reopen':
        bpy.ops.preferences.addon_enable(module=module)
    else:
        raise ValueError(mode)
except RuntimeError as exc:
    assert 'Transactions currently require Windows' in str(exc), str(exc)
    assert module not in bpy.context.preferences.addons
    root = Path(repo.directory) / 'toon_workflow'
    with ZipFile(candidate) as z:
        assert all((root / n).read_bytes() == z.read(n) for n in z.namelist())
    print(json.dumps({'build': bpy.app.build_hash.decode(), 'mode': mode,
                      'registered': False, 'installed_files_verified': True, 'error': str(exc)}))
else:
    raise AssertionError('Expected intact production registration guard to refuse this host')

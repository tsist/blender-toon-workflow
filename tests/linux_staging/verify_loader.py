import ctypes as ct
import gc
import hashlib
from importlib import import_module
import json
from pathlib import Path
import sys
import threading
import time
from types import ModuleType
from unittest.mock import patch

import os
root = Path(os.environ['TOON_TEST_OUTPUT']).resolve(strict=True)
src = Path(os.environ['TOON_TEST_EXTRACTED']).resolve(strict=True) / 'toon_viewport_preview/_native_runtime'
# Import just the components, without giving this isolated test package add-on registration.
pkg = ModuleType('toon_native_trial')
pkg.__path__ = [str(src)]
sys.modules[pkg.__name__] = pkg
get = lambda name: import_module(pkg.__name__ + '.' + name)
platform = get('lifecycle.platform_loader')
lifecycle = get('lifecycle.native_scope')
load = get('trial_build')
projection = get('object_job.frame_projection.borrow')
assert platform.platform_tag() == 'linux-x64'
assert load.native_library().name == 'libtoon_outline_core.so'
with patch.object(sys, 'platform', 'win32'), patch.object(platform.sysconfig, 'get_platform', return_value='win-amd64'):
    assert platform.open_options() == {'winmode': 0x800}
    assert load.native_library().name == 'toon_outline_core.dll'
with patch.object(platform.sysconfig, 'get_platform', return_value='linux-aarch64'):
    try:
        platform.platform_tag()
    except RuntimeError:
        pass
    else:
        raise AssertionError('unqualified platform accepted')

native_path = load.native_library().resolve(strict=True)
assert native_path.read_bytes()[:4] == bytes.fromhex('7f454c46')
for i in range(12):
    owner = lifecycle.NativeLibrary(native_path)
    token = lifecycle.Cancellation(owner)
    abi = owner.native_chain_abi
    abi.argtypes, abi.restype = [], ct.c_uint32
    assert abi() == 1 and str(native_path) in Path('/proc/self/maps').read_text()
    assert token.cancel() is True
    if i % 2:
        token.close()  # The other iterations exercise abandoned handle cleanup.
    owner.close()
    owner.close()
    try:
        abi()
    except lifecycle.ScopeClosed:
        pass
    else:
        raise AssertionError('retained export remained callable after close')
    assert token.cancel() is False

f = root / 'loader_fixture.so'
for n in range(8):
    owner = lifecycle.NativeLibrary(f)
    witness = ct.CDLL(str(f), **platform.open_options())
    witness.freed_count.argtypes, witness.freed_count.restype = [], ct.c_int
    n0 = witness.freed_count()
    owner.fresh_buffer.argtypes, owner.fresh_buffer.restype = [], ct.c_void_p
    address = owner.fresh_buffer()
    assert address
    factory = projection.LeaseFactory(owner, 'release_buffer')
    lease = factory(address)
    full = lease.array(address, 'int32', (3,))
    sliced = full[1:]
    assert not sliced.flags.writeable
    del lease, full, factory
    extra = {}
    def try_wrong_thread():
        try:
            owner.close()
        except RuntimeError:
            extra['wrong_thread_close_refused'] = True
    t = threading.Thread(target=try_wrong_thread)
    t.start(); t.join(5)
    assert extra == {'wrong_thread_close_refused': True}
    owner.close()
    # Remove the witness's original pin, so the borrowed slice owns the only
    # live reference. Reopening to observe freed_count uses the preserved image.
    platform.release_reference(witness._handle)
    assert str(f) in Path('/proc/self/maps').read_text()
    assert sliced.tolist() == [7,11]
    witness = ct.CDLL(str(f), **platform.open_options())
    assert witness.freed_count() == n0
    del sliced
    gc.collect()
    assert witness.freed_count() == n0+1
    platform.release_reference(witness._handle)

f = root / 'loader_fixture.so'
owner = lifecycle.NativeLibrary(f)
entered, release = threading.Event(), threading.Event()
callback_abi = ct.CFUNCTYPE(ct.c_int)
def callback():
    entered.set()
    assert release.wait(5)
    return 31
invoke = owner.witness_callback
invoke.argtypes, invoke.restype = [callback_abi], ct.c_int
results = []
t = threading.Thread(target=lambda: results.append(invoke(callback_abi(callback))))
t.start(); assert entered.wait(5)
timer = threading.Timer(0.05, release.set)
timer.start()
owner.close()
t.join(5); timer.join(5)
assert results == [31]

try:
    import bpy
except ModuleNotFoundError:
    host = {'type':'cpython','python':sys.version.split()[0]}
else:
    assert bpy.app.version[:3] == (5,3,0) and bpy.app.build_hash == b'02f0899d78e3'
    assert not any('toon_workflow' in key for key in bpy.context.preferences.addons.keys())
    host = {'type':'blender-python','blender':bpy.app.version_string,'build':bpy.app.build_hash.decode()}
out = {'host':host,'core_sha256':hashlib.sha256(native_path.read_bytes()).hexdigest(),
       'core_roundtrips':12,'borrowed_view_roundtrips':8,'guarded_exports_refused_after_retirement':True,
       'active_native_callback_drained_before_release':True,'windows_options_only_mocked':True,
       'full_plugin_enabled':False,'windows_runtime_verified':False}
(root / ('loader-'+host['type']+'.json')).write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))

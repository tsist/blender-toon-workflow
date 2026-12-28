# SPDX-License-Identifier: GPL-3.0-or-later
"""Process ownership for the isolated, ordinary-entry Toon candidate."""

from collections import deque
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from functools import wraps
from hashlib import sha256
from importlib import import_module
import json
from os import environ
from pathlib import Path
from threading import RLock, current_thread, main_thread
from unittest.mock import patch
from weakref import WeakSet


@dataclass(slots=True)
class _Active:
    scope: ExitStack
    runtime: object
    wakeup: object
    authorities: WeakSet


class RuntimeOwner:
    def __init__(self, mount):
        self._mount = mount
        self._lock = RLock()
        self._active = None
        self._transition = False
        self._rendering = False

    @staticmethod
    def _main():
        if current_thread() is not main_thread():
            raise RuntimeError('Toon registration and scene transitions require Blender main thread')

    def register(self, addon):
        self._main()
        with self._lock:
            if self._transition:
                raise RuntimeError('Toon registration reentered a scene transition')
            if self._active is not None and addon._registered:
                return
            if self._active is not None or addon._registered:
                raise RuntimeError('The candidate requires the normal Pencil package registration entry')
            self._transition = True
        try:
            with ExitStack() as stack:
                runtime, wakeup, authorities = self._mount(stack, addon)
                self._bound_history(runtime.visibility)
                addon.register()
                self._active = _Active(stack.pop_all(), runtime, wakeup, authorities)
        finally:
            with self._lock:
                self._transition = False

    @staticmethod
    def _bound_history(visibility):
        # The live probe can retain its full trace. The registered candidate
        # owns a bounded history for the entire Blender process.
        receipts = deque(visibility.receipts, maxlen=64)
        visibility._native.receipts = visibility.receipts = receipts
        visibility.gpu_receipts = deque(visibility.gpu_receipts, maxlen=64)

    @contextmanager
    def scene_reset(self):
        self._main()
        with self._lock:
            active = self._active
            if self._rendering:
                raise RuntimeError('Finish the active Toon render before replacing its scene')
            # unregister itself invokes the ordinary load cleanup.
            owns_transition = not self._transition
            self._transition = True
        try:
            with ExitStack() as releases:
                if active is not None:
                    for authority in active.authorities:
                        releases.callback(authority.clear)
                    releases.callback(active.runtime.connectivity.clear)
                    releases.callback(active.runtime.visibility.clear)
                    releases.callback(active.wakeup.close)
                yield
        finally:
            if owns_transition:
                with self._lock:
                    self._transition = False

    def retire(self, cleanup):
        self._main()
        with self._lock:
            if self._rendering or self._transition:
                raise RuntimeError('Finish the active Toon operation before unregistering')
            active = self._active
            self._transition = True
        try:
            with ExitStack() as releases:
                if active is not None:
                    releases.callback(active.scope.close)
                    releases.callback(cleanup)
                    active.wakeup.close()
                else:
                    cleanup()
        finally:
            with self._lock:
                self._active = None
                self._transition = False

    @contextmanager
    def render_job(self, *, frame_plan=False):
        with self._lock:
            if self._active is None or self._transition or self._rendering:
                raise RuntimeError('A current, exclusive Toon render context is required')
            self._rendering = True
            runtime = self._active.runtime
        try:
            plan = runtime.frame_plan_scope() if frame_plan else nullcontext()
            with runtime.visibility.gpu_scope(), plan:
                yield runtime
        finally:
            with self._lock:
                self._rendering = False

    @contextmanager
    def render_object_ticket(self, cancelled_error):
        from ._native_runtime.viewport.cancel_request.ticket import RequestPool

        with self._lock:
            if not self._rendering or self._active is None:
                raise RuntimeError('A native Object worker requires an active Toon render job')
            pool = RequestPool(self._active.runtime.dll, cancelled_error)
        token = pool.create()
        try:
            yield token
        finally:
            token.cancel()


@contextmanager
def _environment(values):
    previous = {key: environ.get(key) for key in values}
    try:
        for key, value in values.items():
            if value is None:
                environ.pop(key, None)
            else:
                environ[key] = value
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                environ.pop(key, None)
            else:
                environ[key] = value


def _mount(stack, addon):
    from ..toon_workflow_addon.runtime_compat import require_joint_build
    import bpy

    require_joint_build(bpy.app)
    if bpy.app.build_hash != b'02f0899d78e3':
        raise RuntimeError('The native candidate requires the measured Blender 5.3 build')
    here = Path(__file__).resolve().parent
    guarded = None
    if (here.parent/'_bundle_closure.py').is_file():
        from .._bundle_closure import hold_bundle
        guarded = hold_bundle(here.parent, stack)
    profile = json.loads((here/'_candidate_runtime.json').read_text(encoding='utf-8'))
    if profile['bundle_guard'] != (guarded is not None):
        raise RuntimeError('The candidate payload guard differs from its staged profile')
    for name, expected in profile['files'].items():
        member = here/'_native_runtime'/name
        if not member.resolve(strict=True).is_relative_to(here/'_native_runtime'):
            raise RuntimeError(f'The registered native candidate member escaped: {name}')
        actual = (guarded.get(member.relative_to(here.parent).as_posix()) if guarded is not None
                  else sha256(member.read_bytes()).hexdigest())
        if actual != expected:
            raise RuntimeError(f'The registered native candidate member changed: {name}')

    # The package was verified and is held against modification for the
    # whole registration. This path is local to the preview subpackage.
    # Standard zipimport verifies PEP 552 hashes. No work is imported early.
    if guarded is not None:
        import sys,importlib.util
        if (sys.implementation.name=='cpython' and sys.version_info[:2]==(3,13)
                and not sys.flags.optimize and importlib.util.MAGIC_NUMBER.hex()=='f30d0d0a'):
            local=sys.modules[__package__].__path__
            location=str(here/'_motion_60fca2e660f28bde.zip')
            if guarded.get('toon_viewport_preview/_motion_60fca2e660f28bde.zip')!='60fca2e660f28bdea66cdcfb1d94aa092929e97efe21326837bf705abf94c739':
                raise RuntimeError('Invalid embedded motion library')
            package=sys.modules[__package__]
            stamp=guarded['bundle.json']
            if getattr(package,'_toon_checked_generation',stamp)!=stamp:
                raise RuntimeError('描边包已更新，请在重新启动 Blender 后启用新版')
            # A loaded child may still belong to a previous zip after addon reload.
            # Do not evict objects retained by Blender or another handler.
            for child in ('motion_preview', 'motion_marks', 'motion_contact', 'motion_occlusion', 'motion_mask', 'motion_distance', '_support.paint_editor_state', '_support.relative_size', 'wire_brush_import', 'dependencies', 'paint_revision', 'paint_preparation'):
                absolute=__package__+'.'+child
                if absolute not in sys.modules:continue
                loaded=sys.modules[absolute]
                loader=getattr(loaded,'__loader__',None)
                source=getattr(loader,'archive',None)
                spec=getattr(loaded,'__spec__',None)
                origin=getattr(spec,'origin',None)
                member=Path(location).joinpath(*child.split('.')).with_suffix('.pyc')
                if (not source or Path(source)!=Path(location) or not origin
                        or Path(origin)!=member or getattr(spec,'loader',None) is not loader
                        or getattr(spec,'name',None)!=absolute):
                    raise RuntimeError('描边模块版本不一致，请在重新启动 Blender 后启用新版')
            package._toon_checked_generation=stamp
            if location not in local:
                local.insert(0,location)
                def detach():
                    if location in local:local.remove(location)
                    # Namespace subpackages have their own path importers.
                    for key in (location, str(Path(location)/'_support'),
                                location+'/_support'):
                        sys.path_importer_cache.pop(key,None)
                stack.callback(detach)
    stack.enter_context(_environment(profile['flags']))
    from ._native_runtime.viewport import viewport_core_hook
    pencil_prefix = addon.__package__
    adapter_prefix = pencil_prefix.rsplit('.', 1)[0]+'.toon_workflow_addon'

    def pencil(name):
        return import_module(pencil_prefix+'.'+name)

    def adapter(name):
        return import_module(adapter_prefix+'.'+name)

    authorities = WeakSet()
    from ._native_runtime.capture_job.verified_access.guard import Authority
    from ._native_runtime.viewport.settle_job.release_wakeup import install as install_wakeup
    initialize = Authority.__init__

    def observe(authority, *args, **kwargs):
        initialize(authority, *args, **kwargs)
        authorities.add(authority)

    # The original installer owns these authorities through its patched Mesh.
    # Observe only synchronous creation so load_pre can retire their snapshots.
    with ExitStack() as registration:
        registration.enter_context(patch.object(Authority, '__init__', observe))
        if 'capture_job/authority_validation/one_shot.py' in profile['source_hashes']:
            from ._native_runtime.capture_job.authority_validation.one_shot import during_registration
            registration.enter_context(during_registration(Authority))
        runtime, _ = stack.enter_context(viewport_core_hook.install(addon, pencil, adapter))
    wakeup = stack.enter_context(install_wakeup(addon))
    from ._native_runtime.capture_job import viewport_mesh_access
    viewport_mesh_access.install(pencil, addon, stack, runtime.metrics)
    if environ.get('TOON_VIEWPORT_CAPTURE_DISPATCH', '1') == '1':
        from ._native_runtime.viewport.capture_dispatch import CaptureDispatch
        dispatch = CaptureDispatch(addon, bpy, metrics=runtime.metrics)
        stack.enter_context(patch.object(addon, '_capture_dispatch', dispatch))
        stack.callback(dispatch.close)
        from ._native_runtime.viewport.capture_prepare import CapturePrepare
        from ._native_runtime.object_job.projection_connectivity.connectivity_hooks import _Connectivity
        baseline = pencil('_object_core.geometry')._triangle_edge_topology

        def new_scratch():
            # Each worker has its own native cache lock and retains no adjacency rows.
            return _Connectivity(runtime.dll, baseline, 1, 1, {})

        scratch = new_scratch()
        stack.callback(scratch.close)
        from ._native_runtime.viewport.streamed_projection import Api as ProjectionApi
        runtime.viewport_capture_prepare = CapturePrepare(
            addon, dispatch, pencil, scratch, new_scratch, stack, ProjectionApi(runtime.dll), runtime.geometry, runtime.dll)
        stack.enter_context(patch.object(addon, '_capture_prepare', runtime.viewport_capture_prepare, create=True))
        dispatch.prepare = runtime.viewport_capture_prepare
        from ._native_runtime.viewport.frame_post_capture import FramePostCapture
        post = FramePostCapture(addon, bpy, dispatch, runtime.metrics,
                                enabled=environ.get('TOON_VIEWPORT_FRAME_POST_CAPTURE') == '1')
        runtime.viewport_frame_post_capture = post
        stack.enter_context(patch.object(addon, '_frame_post_capture', post, create=True))
        stack.callback(post.close)
    return runtime, wakeup, authorities


_owner = RuntimeOwner(_mount)


def register(addon):
    _owner.register(addon)


def unregister(addon):
    _owner.retire(addon.unregister)


def reset_scene(action):
    @wraps(action)
    def wrapped(*args, **kwargs):
        with _owner.scene_reset():
            return action(*args, **kwargs)
    return wrapped


def exit_pre(clean_scene, *args):
    _owner.retire(lambda: clean_scene(*args))


def render_job(*, frame_plan=False):
    return _owner.render_job(frame_plan=frame_plan)


def render_object_ticket(cancelled_error):
    return _owner.render_object_ticket(cancelled_error)


def capture_line(capture, depsgraph, *, connectivity_cache=None, one_shot=False):
    if one_shot and connectivity_cache is None:
        from ._native_runtime.capture_job.authority_validation.one_shot import capture_once
        return capture_once(capture, depsgraph)
    return capture(depsgraph, connectivity_cache=connectivity_cache)

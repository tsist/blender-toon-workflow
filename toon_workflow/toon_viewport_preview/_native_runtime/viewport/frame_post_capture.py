# SPDX-License-Identifier: GPL-3.0-or-later
"""Offer a fully evaluated Timeline frame to the ordinary capture queue."""

from collections import OrderedDict, deque
from threading import get_ident
from time import perf_counter_ns


class FramePostCapture:
    def __init__(self, addon, bpy, capture, metrics, *, enabled=False):
        self.enabled = enabled
        self.profile = deque(maxlen=64)
        self._addon = addon
        self._bpy = bpy
        self._capture = capture
        self._metrics = metrics
        self._owner = get_ident()
        self._timer = self._pump
        self._pending = OrderedDict()
        self._closed = False
        metrics.update(capture_post_events=0, capture_post_admitted=0, capture_post_dropped=0,
                       capture_post_failures=0)

    def notice(self, scene):
        addon = self._addon
        if (not self.enabled or self._closed or get_ident() != self._owner
                or not addon._registered or self._bpy.app.background):
            return
        pointer = scene.as_pointer()
        if not any(state.scene == pointer and state.navigation_release.tracking for state in addon._states.values()):
            return
        self._metrics['capture_post_events'] += 1
        self._pending[pointer] = (addon._reset_epoch, scene.frame_current, scene.frame_subframe, perf_counter_ns())
        timers = self._bpy.app.timers
        if not timers.is_registered(self._timer):
            try:
                timers.register(self._timer, first_interval=0., persistent=False)
            except RuntimeError:
                self._pending.clear()
                self._metrics['capture_post_failures'] += 1

    def clear(self):
        self._pending.clear()
        timers = self._bpy.app.timers
        if timers.is_registered(self._timer):
            timers.unregister(self._timer)

    def close(self):
        self._closed = True
        self.clear()

    def _admit(self, state, key, observed):
        addon = self._addon
        surface = self._capture._resolve(key)
        if surface is None or key in addon._errors or self._capture._output_waiting(key):
            return
        window, area, region = surface
        with self._bpy.context.temp_override(window=window, area=area, region=region):
            context = self._bpy.context
            scene = context.scene
            view = context.region_data
            replay = addon.playback_cache.active_frame(scene)
            settings = getattr(scene, addon.PROP)
            if (addon._states.get(key) is not state
                    or addon._state_key(context) != key or view is None or view.view_perspective == 'CAMERA'
                    or (addon._reset_epoch, scene.frame_current, scene.frame_subframe) != observed[:3]
                    or not settings.enabled or settings.style_mode != 'PRESET'
                    or not addon.viewport_scope.enabled(window.screen, area, context.space_data)
                    or not self._capture._ordinary_context(context, replay) or addon._camera_runs
                    or not state.navigation_release.tracking):
                return
            if state.update(context, capture_only=True):
                self._metrics['capture_post_admitted'] += 1
                self.profile.append(dict(state_id=id(state), request=state.request, frame=list(observed[1:3]),
                                         frame_post_ns=observed[3], scheduled_ns=perf_counter_ns()))

    def _pump(self):
        if self._closed or not self.enabled:
            self._pending.clear()
            return None
        pending = tuple(self._pending.items())
        self._pending.clear()
        for scene, observed in pending:
            for key, state in tuple(self._addon._states.items()):
                if state.scene != scene or not state.navigation_release.tracking:
                    continue
                old = self._metrics['capture_post_admitted']
                try:
                    self._admit(state, key, observed)
                except (ReferenceError, RuntimeError, AttributeError, TypeError, ValueError) as error:
                    self._metrics['capture_post_failures'] += 1
                    self._metrics['capture_post_last_failure'] = type(error).__name__
                if self._metrics['capture_post_admitted'] == old:
                    self._metrics['capture_post_dropped'] += 1
        return .001 if self._pending else None

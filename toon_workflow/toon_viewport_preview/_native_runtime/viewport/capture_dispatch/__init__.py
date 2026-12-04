# SPDX-License-Identifier: GPL-3.0-or-later
"""Owner-thread scheduling for an ordinary viewport's pending mesh capture."""

from collections import OrderedDict
from dataclasses import dataclass
from threading import get_ident
from time import perf_counter
from weakref import WeakKeyDictionary


_GEOMETRY = 'geometry_preparation'
_NEXT_SLICE = .001


@dataclass(frozen=True, slots=True)
class _Target:
    view: tuple
    request: int
    key: tuple
    reset_epoch: int
    shading: str


@dataclass(slots=True)
class _Capture:
    target: _Target
    generator: object


@dataclass(slots=True)
class _Delivery:
    target: _Target
    value: object
    error: Exception | None
    prepare: object

    def __next__(self):
        value, error = self.value, self.error
        self.value = self.error = None
        if error is not None:
            raise error
        raise StopIteration(value)

    def close(self):
        from ..capture_prepare import retire_geometry
        if self.value is not None:
            retire_geometry(self.prepare, self.value[0])
        self.value = self.error = None


def _matrix(value):
    return tuple(component for row in value for component in row)


class CaptureDispatch:
    """One Blender timer serves owning-thread capture in round-robin order."""

    def __init__(self, addon, bpy, *, metrics=None):
        self._addon = addon
        self._bpy = bpy
        self._timers = bpy.app.timers
        self._timer = self._pump
        self._owner = get_ident()
        self._jobs = OrderedDict()
        self._ordinary = WeakKeyDictionary()
        self._stepping = None
        self._in_timer = False
        self._closed = False
        self._summary = dict(scheduled=0, slices=0, completed=0, cancelled=0, failed=0,
                             ordinary_fallback=0, coalesced_redraws=0, deferred_mark_draws=0,
                             max_slice_seconds=0.)
        self._metrics = metrics
        self.prepare = None
        if metrics is not None:
            metrics.update(('capture_dispatch_' + key, val) for key, val in self._summary.items())

    def _main(self):
        if get_ident() != self._owner:
            raise RuntimeError('Viewport capture dispatch requires the Blender owning thread')

    def _record(self, key, amount=1):
        val = self._summary[key] + amount
        self._summary[key] = val
        if self._metrics is not None:
            self._metrics['capture_dispatch_' + key] = val

    def summarize(self):
        return dict(self._summary, pending=len(self._jobs))

    def _output_waiting(self, key):
        addon = self._addon
        return (any(target == key for target, _ in addon._captures)
                or any(row['key'] == key and row['status'] == 'QUEUED'
                       for row in addon._output_jobs.values()))

    def _same_request(self, state, target):
        addon = self._addon
        return (not self._closed and addon._registered and addon._reset_epoch == target.reset_epoch
                and addon._states.get(target.view) is state and target.view not in addon._errors
                and not state.refined and state.request == target.request and state.key == target.key
                and state.geometry_request == target.key[:2])

    def _same_region(self, target, window, area, region):
        if (window.as_pointer() != target.view[0] or area.as_pointer() != target.view[1]
                or region.as_pointer() != target.view[2] or window.scene.as_pointer() != target.view[3]
                or window.view_layer.as_pointer() != target.view[4]
                or (window.scene.frame_current, window.scene.frame_subframe) != target.key[8]
                or self._addon._geometry_epoch(window.scene) != target.key[0]
                or area.type != 'VIEW_3D' or region.type != 'WINDOW'
                or (region.width, region.height) != target.key[2:4]):
            return False
        space = area.spaces.active
        return (space.shading.type == target.shading
                and getattr(window.scene, self._addon.PROP).enabled
                and self._addon.viewport_scope.enabled(window.screen, area, space))

    def _ordinary_context(self, context, replay):
        addon = self._addon
        if (replay is not None or context.mode != 'OBJECT'
                or addon._navigation_active(context.window)
                or addon.playback_view.scene_for_display(context.scene) != context.scene):
            return False
        owner = addon.playback_cache.owner(context.scene)
        return owner is None or owner.state != 'BUILDING'

    def _validate(self, state, ticket, context):
        addon = self._addon
        target = ticket.target
        if (self._jobs.get(state) is not ticket or not self._same_request(state, target)
                or addon._state_key(context) != target.view
                or not self._same_region(target, context.window, context.area, context.region)
                or not self._ordinary_context(context, addon.playback_cache.active_frame(context.scene))):
            return False
        view = context.region_data
        settings = getattr(context.scene, addon.PROP)
        preset = settings.preset_text if settings.style_mode == 'PRESET' else None
        return (view is not None
                and _matrix(view.view_matrix) == target.key[4]
                and _matrix(view.perspective_matrix) == target.key[5]
                and bool(view.is_perspective) == target.key[7]
                and (preset.as_pointer() if preset is not None else None) == target.key[9]
                and addon._style_signature(settings) == target.key[6]
                and addon._capture_members(context, addon._source_members(context), None) == target.key[1])

    def _resolve(self, key):
        manager = self._bpy.context.window_manager
        managers = (manager,) if manager is not None else self._bpy.data.window_managers
        for manager in managers:
            for window in manager.windows:
                if window.as_pointer() != key[0]:
                    continue
                for area in window.screen.areas:
                    if area.as_pointer() == key[1] and area.type == 'VIEW_3D':
                        for region in area.regions:
                            if region.as_pointer() == key[2] and region.type == 'WINDOW':
                                return window, area, region
                return None
        return None

    def _drop(self, state):
        self._jobs.pop(state, None)
        if not self._jobs and not self._in_timer and self._timers.is_registered(self._timer):
            self._timers.unregister(self._timer)

    def retire(self, state):
        """Drop queued work and tell State to defer closing an executing generator."""
        self._main()
        if state in self._jobs:
            self._drop(state)
            self._record('cancelled')
        self._ordinary.pop(state, None)
        return self._stepping is state

    def clear(self):
        self._main()
        for state in tuple(self._jobs):
            if not self.retire(state):
                state.cancel_geometry_preparation()
        self._ordinary.clear()

    def close(self):
        self._main()
        self._closed = True
        self.clear()

    def in_slice(self, state, name):
        return self._stepping is state and name == _GEOMETRY

    def _timer_alive(self):
        return self._in_timer or self._timers.is_registered(self._timer)

    def _same_ticket(self, key, state, window, area, region):
        ticket = self._jobs.get(state)
        if (ticket is None or not self._timer_alive() or ticket.target.view != key
                or ticket.generator is not state.geometry_preparation
                or not self._same_request(state, ticket.target) or self._output_waiting(key)):
            return False
        try:
            return (self._same_region(ticket.target, window, area, region)
                    and not self._addon._navigation_active(window))
        except ReferenceError:
            return False

    def owns(self, key, state, window, area, region):
        """Suppress only the speculative unrefined redraw for this target."""
        current = self._same_ticket(key, state, window, area, region)
        if current:
            self._record('coalesced_redraws')
        return current

    def defer_marks(self, state, context):
        current = self._same_ticket(self._addon._state_key(context), state, context.window, context.area, context.region)
        if current:
            self._record('deferred_mark_draws')
        return current

    def advance(self, state, context, replay):
        """Called from State.update at its normal geometry capture boundary."""
        self._main()
        if self._stepping is state:
            return False, None
        addon = self._addon
        target = _Target(addon._state_key(context), state.request, state.key, addon._reset_epoch,
                         context.space_data.shading.type)
        prior = self._jobs.get(state)
        ordinary_context = self._ordinary_context(context, replay)
        output_waiting = self._output_waiting(target.view)
        if prior is not None:
            if prior.target == target and prior.generator is state.geometry_preparation:
                alive = self._timer_alive()
                if alive and ordinary_context and not output_waiting:
                    return False, None
                # Explicit export work keeps its capture generator and normal
                # foreground priority. Cancelled/changed sources start a fresh one.
                self._drop(state)
                if not ordinary_context:
                    state.cancel_geometry_preparation()
                    context.area.tag_redraw()
                    self._record('cancelled')
                    return False, None
                if not alive:
                    self._ordinary[state] = target
                    self._record('ordinary_fallback')
            else:
                self._drop(state)
                self._record('cancelled')
                if prior.generator is state.geometry_preparation:
                    state.cancel_geometry_preparation()
                    context.area.tag_redraw()
                    return False, None
        # A completion re-enters the regular draw admission path and may publish
        # only when its owning request is still current.
        if isinstance(state.geometry_preparation, _Delivery):
            if (state.geometry_preparation.target == target and ordinary_context
                    and self._same_request(state, target)):
                return state._advance(_GEOMETRY, context)
            state.cancel_geometry_preparation()
            context.area.tag_redraw()
            self._record('cancelled')
            return False, None

        if (not self._same_request(state, target) or self._ordinary.get(state) == target
                or not ordinary_context or output_waiting):
            return state._advance(_GEOMETRY, context)
        if not self._enqueue(state, target):
            self._ordinary[state] = target
            self._record('ordinary_fallback')
            return state._advance(_GEOMETRY, context)
        return False, None

    def schedule_only(self, state, context, replay):
        """Enqueue the same authoritative capture without advancing RNA in this timer."""
        self._main()
        addon = self._addon
        target = _Target(addon._state_key(context), state.request, state.key, addon._reset_epoch,
                         context.space_data.shading.type)
        if (self._stepping is state or state in self._jobs
                or state.geometry_preparation is None or isinstance(state.geometry_preparation, _Delivery)
                or not self._same_request(state, target) or self._ordinary.get(state) == target
                or not self._ordinary_context(context, replay) or self._output_waiting(target.view)):
            return False
        return self._enqueue(state, target)

    def _enqueue(self, state, target):
        self._jobs[state] = _Capture(target, state.geometry_preparation)
        try:
            if not self._timers.is_registered(self._timer):
                self._timers.register(self._timer, first_interval=0., persistent=False)
        except RuntimeError:
            self._drop(state)
            return False
        self._record('scheduled')
        state.status = 'PREPARING'
        return True

    def _discard(self, state, ticket, area=None):
        fallback = self._same_request(state, ticket.target)
        if self._jobs.get(state) is ticket:
            self._drop(state)
            self._record('cancelled')
        if state.geometry_preparation is ticket.generator:
            state.cancel_geometry_preparation()
        if fallback:
            self._ordinary[state] = ticket.target
            self._record('ordinary_fallback')
        if area is not None:
            area.tag_redraw()

    def _step(self, state, ticket, context):
        if (state.geometry_preparation is not ticket.generator or not self._validate(state, ticket, context)):
            self._discard(state, ticket, context.area)
            return
        if self._output_waiting(ticket.target.view):
            self._drop(state)
            context.area.tag_redraw()
            return
        self._stepping = state
        start = perf_counter()
        value = error = None
        try:
            ready, value = state._advance(_GEOMETRY, context)
        except Exception as failure:
            ready, error = True, failure
        finally:
            self._stepping = None
            self._record('slices')
            elapsed = perf_counter() - start
            if elapsed > self._summary['max_slice_seconds']:
                self._record('max_slice_seconds', elapsed - self._summary['max_slice_seconds'])
        if not self._validate(state, ticket, context):
            if ready and value is not None:
                from ..capture_prepare import retire_geometry
                retire_geometry(self.prepare, value[0])
            self._discard(state, ticket, context.area)
            return
        if ready:
            self._drop(state)
            state.geometry_preparation = _Delivery(ticket.target, value, error, self.prepare)
            self._record('failed' if error is not None else 'completed')
            context.area.tag_redraw()

    def _pump(self):
        self._main()
        if self._closed or not self._jobs:
            return None
        self._in_timer = True
        state, ticket = next(iter(self._jobs.items()))
        self._jobs.move_to_end(state)
        area = None
        try:
            resolved = self._resolve(ticket.target.view)
            if resolved is None:
                self._discard(state, ticket)
            else:
                window, area, region = resolved
                with self._bpy.context.temp_override(window=window, area=area, region=region):
                    self._step(state, ticket, self._bpy.context)
        except Exception:
            # An unavailable RNA context may become valid on the next draw.
            # Let the regular draw either retry or report the context error.
            try:
                self._discard(state, ticket, area)
            except ReferenceError:
                pass  # The region was removed while dropping its request.
        finally:
            self._in_timer = False
        return _NEXT_SLICE if self._jobs and not self._closed else None

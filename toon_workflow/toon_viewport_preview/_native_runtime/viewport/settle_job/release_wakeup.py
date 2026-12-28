"""Wake the owning Blender region once its current settle deadline elapses."""

from collections import deque
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from os import environ
from time import perf_counter
from unittest.mock import patch
from weakref import ref


@dataclass(frozen=True, slots=True)
class Ticket:
    target: tuple
    request: int
    reset_epoch: int
    deadline: float
    worker: int | None = None


@dataclass(slots=True)
class Pending:
    ticket: Ticket
    callback: object


class ReleaseWakeup:
    """A main-thread timer per pending area. No RNA object survives the draw call."""

    def __init__(self, timers, clock, resolve):
        self.timers = timers
        self.clock = clock
        self.resolve = resolve
        self.pending = {}
        self.counters = dict(armed=0, coalesced=0, fired=0, canceled=0, dropped=0, early_dispatch=0)
        self.events = deque(maxlen=64)

    def arm(self, state, target, reset_epoch, deadline):
        identity = id(state)
        worker = state.phase_ticket if state.status == 'PREPARING' else None
        ticket = Ticket(target, state.request, reset_epoch, deadline, worker)
        previous = self.pending.get(identity)
        if previous is not None and previous.ticket == ticket:
            self.counters['coalesced'] += 1
            return
        self.disarm(state)
        owner = ref(state)

        def fire():
            pending = self.pending.get(identity)
            if pending is None or pending.callback is not fire:
                return None
            waiting = owner()
            phase = ticket.worker
            if (waiting is None or waiting.request != ticket.request or
                    (phase is None and waiting.status != 'WAITING') or
                    (phase is not None and (waiting.status != 'PREPARING' or waiting.phase_ticket != phase))):
                self.pending.pop(identity, None)
                self.counters['dropped'] += 1
                return None
            # Let the scheduler advance even when an older cancelled request
            # is ahead of this one. Do not repaint Blender to poll a Future.
            if phase is not None and waiting._waiting_for_worker():
                return .006
            remaining = ticket.deadline - self.clock()
            if remaining > 0.:
                self.counters['early_dispatch'] += 1
                return remaining
            self.pending.pop(identity, None)
            redraw = self.resolve(waiting, ticket)
            if redraw is None:
                self.counters['dropped'] += 1
                return None
            now = self.clock()
            redraw()
            self.counters['fired'] += 1
            self.events.append(dict(request=ticket.request, deadline=ticket.deadline,
                                    wake=now, worker=phase,
                                    lateness_ms=0. if phase is not None else max(0., now - ticket.deadline) * 1000))
            return None

        self.pending[identity] = Pending(ticket, fire)
        try:
            delay = .006 if worker is not None else max(0., deadline - self.clock())
            self.timers.register(fire, first_interval=delay, persistent=False)
        except Exception:
            self.pending.pop(identity, None)
            raise
        self.counters['armed'] += 1

    def disarm(self, state):
        self._cancel(id(state))

    def _cancel(self, identity):
        old = self.pending.pop(identity, None)
        if old is not None:
            if self.timers.is_registered(old.callback):
                self.timers.unregister(old.callback)
            self.counters['canceled'] += 1

    def close(self):
        for identity in tuple(self.pending):
            self._cancel(identity)

    def report(self):
        return dict(self.counters, pending=len(self.pending), events=list(self.events))


def settle_deadline(state, delay):
    navigation = state.navigation_release
    if navigation.tracking:
        if navigation.quiet_request == state.request:
            return navigation.quiet_since + delay
        return None
    return state.change_time + delay


def redraw_if_current(viewport, windows, state, ticket):
    """Resolve pointers afresh because a draw can schedule work before area destruction."""
    window_id, area_id, region_id, scene_id, layer_id = ticket.target
    if (not viewport._registered or viewport._reset_epoch != ticket.reset_epoch
            or viewport._states.get(ticket.target) is not state or ticket.target in viewport._errors):
        return None
    try:
        for window in windows:
            if window.as_pointer() != window_id:
                continue
            if window.scene.as_pointer() != scene_id or window.view_layer.as_pointer() != layer_id:
                return None
            if state.key is None or state.key[0] != viewport._geometry_epoch(window.scene):
                return None
            if viewport._navigation_active(window):
                return None
            scene = viewport.playback_view.scene_for_display(window.scene)
            settings = getattr(scene, viewport.PROP, None)
            if settings is None or not settings.enabled:
                return None
            for area in window.screen.areas:
                if area.as_pointer() != area_id:
                    continue
                if area.type != 'VIEW_3D' or not viewport.viewport_scope.enabled(window.screen, area, area.spaces.active):
                    return None
                if any(region.type == 'WINDOW' and region.as_pointer() == region_id for region in area.regions):
                    return area.tag_redraw
                return None
    except ReferenceError:
        return None
    return None


@contextmanager
def install(viewport, *, delay_seconds=.04):
    """Install after viewport_core_hook and before any probe draw instrumentation."""
    import bpy

    if not .035 <= delay_seconds <= .050:
        raise ValueError('Quiet interval must be from 35 through 50 milliseconds')
    state_type = viewport.State
    stock_update, stock_close = state_type.update, state_type.close

    def resolve(state, ticket):
        wm = bpy.context.window_manager
        return redraw_if_current(viewport, wm.windows, state, ticket) if wm is not None else None

    if environ.get('TOON_AUDIT_WINDOW_DEADLINE') == '1':
        from .window_deadline import make_wakeup
        wakeup = make_wakeup(ReleaseWakeup, bpy.app.timers, perf_counter, resolve, lambda: bpy.data.window_managers)
    else:
        wakeup = ReleaseWakeup(bpy.app.timers, perf_counter, resolve)

    def update(state, context, members=None, *, capture_only=False):
        if capture_only:
            scheduled = stock_update(state, context, members, capture_only=True)
            if scheduled:
                wakeup.disarm(state)
            return scheduled
        try:
            ready = stock_update(state, context, members)
            deadline = None
            if state.status == 'WAITING':
                deadline = settle_deadline(state, state._settle_delay(delay_seconds))
            elif (state.status == 'PREPARING' and state.phase_ticket is not None
                  and isinstance(state.work_progress,dict)
                  and state.work_progress.get('stage')=='style-build-wait'):
                # A job may have finished between its last poll and this
                # line. Arm even in that case to avoid losing its redraw.
                deadline = 0.
            if deadline is None:
                wakeup.disarm(state)
            else:
                wakeup.arm(state, viewport._state_key(context), viewport._reset_epoch, deadline)
            return ready
        except Exception:
            wakeup.disarm(state)
            raise

    def close(state):
        wakeup.disarm(state)
        return stock_close(state)

    with ExitStack() as scope:
        scope.enter_context(patch.object(state_type, '_worker_wakeup', True))
        scope.enter_context(patch.object(viewport, '_IDLE_SECONDS', delay_seconds))
        scope.enter_context(patch.object(state_type, 'update', update))
        scope.enter_context(patch.object(state_type, 'close', close))
        scope.callback(wakeup.close)
        yield wakeup

"""Admit one detached final-view request at modal release and debounce its work."""

from dataclasses import dataclass
from time import perf_counter


@dataclass(frozen=True, slots=True)
class QuietWork:
    request: int
    view_key: object
    deadline: float

    def matches(self, state):
        return self.request == state.request and self.view_key == state.key


def invalidate(state):
    state._toon_quiet_work = None


def may_submit(state, now, idle, eligible):
    """Return True only for this request's already captured, stationary view."""
    navigation = state.navigation_release
    if not eligible:
        invalidate(state)
        return False
    if navigation.tracking:
        # The calling State has already checked that Blender's native modal
        # is gone. A subsequent gesture invalidates this request as usual.
        state._toon_quiet_work = QuietWork(state.request, state.key, now + idle)
        navigation.tracking = False
        navigation.quiet_request = state.request
        navigation.quiet_since = now
        return True
    ticket = getattr(state, '_toon_quiet_work', None)
    return ticket is not None and ticket.matches(state)


def worker_deadline(state):
    ticket = getattr(state, '_toon_quiet_work', None)
    if ticket is not None and not state.navigation_release.tracking and ticket.matches(state):
        return ticket.deadline
    return None


def wait_until_quiet(deadline, retired, checkpoint, cancelled, clock=perf_counter):
    checkpoint()
    if deadline is not None:
        delay = deadline - clock()
        if delay > 0:
            retired.wait(delay)
    if retired.is_set():
        raise cancelled('Final view superseded during the quiet interval')
    checkpoint()


def await_latest(scheduler, owner, ticket, still_current, cancelled):
    """Pump the manager even while our request is queued behind an older one."""
    while still_current():
        ready, result = scheduler.poll(owner, ticket)
        if ready and still_current():
            return result
        yield {'stage': 'style-build-wait'}
    raise cancelled('Final view changed before its author work could publish')

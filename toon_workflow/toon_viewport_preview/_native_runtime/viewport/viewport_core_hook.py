"""Private live-probe adapter for a single detached, cancellable authoring job."""

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager, ExitStack, nullcontext
from dataclasses import dataclass, replace
from collections import deque
from inspect import getsource
from os import environ
from threading import Event
from time import perf_counter, perf_counter_ns
from ..viewport.cancel_request.ticket import RequestPool


def consume(steps, checkpoint):
    with closing(steps):
        while True:
            checkpoint()
            try:
                next(steps)
            except StopIteration as result:
                checkpoint()
                return result.value


@dataclass(frozen=True, slots=True)
class FrameRequest:
    frame: object
    chain_inputs: tuple | None
    need_intersections: bool
    parts: dict
    paint_revision: object | None = None

    @property
    def geometry(self):
        return self.frame.geometry

    @property
    def view(self):
        return self.frame.view

    @property
    def projection(self):
        return self.frame.projection

    @property
    def width(self):
        return self.frame.width

    @property
    def height(self):
        return self.frame.height

    @property
    def perspective(self):
        return self.frame.perspective


def _world_sources(pencil, request, checkpoint):
    geometry, parts = request.geometry, request.parts
    parts['intersection_reused'] = hasattr(geometry, 'intersection_sources')
    started = perf_counter()
    if request.need_intersections and not parts['intersection_reused']:
        capture = getattr(geometry, 'capture_prepare', None)
        world = capture.early_world if capture is not None else None
        sources = world.consume(checkpoint) if world is not None else None
        parts.update(world.receipt(capture.timing['finished_ns']) if world is not None else
                     dict(world_early_enabled=0, world_early_adopted=0, world_early_spatial_rows=0,
                          world_early_world_ms=0., world_early_overlap_ms=0.))
        geometry.intersection_sources = (sources if sources is not None else consume(
            pencil('intersection_sources').capture_steps(geometry.meshes, backend='cpu'), checkpoint))
    parts['intersection_ms'] = (perf_counter() - started) * 1000
    if request.need_intersections:
        stats = geometry.intersection_sources['stats']
        parts['intersection_backend'] = stats['pair_stats']['backend']
        parts['intersection_exact_cases'] = stats['exact_boundary_fallbacks']


def _phase_from_parents(viewport, request, partition, checkpoint):
    frame, parts = request.frame, request.parts
    geometry = frame.geometry
    phase = frame.chain_phase
    parts['chain_reused'] = phase is not None
    started = perf_counter()
    if request.chain_inputs is not None and phase is None:
        bindings, controls = request.chain_inputs
        payload = consume(viewport.chain_snapshot.snapshot_steps(
            geometry, frame.plan, frame.view, frame.projection, frame.perspective,
            frame.width, frame.height, frame.scale, frame.settings, bindings, controls,
            share_geometry=True, phase_inputs=(partition, getattr(geometry, 'intersection_sources', None))), checkpoint)
        if viewport.dash_controls.needs_metric(frame.dash_patterns):
            payload['include_dash_metric'] = True
        phase = viewport.chain_compute.compute_snapshot(payload, checkpoint)
    parts['chain_ms'] = (perf_counter() - started) * 1000
    return phase


def _await_worker(future, checkpoint, *, parents=None):
    watched = (future,) if parents is None else (parents, future)
    while True:
        checkpoint()
        if future.done():
            return future.result()
        if parents is not None and parents.done():
            return parents.result()
        wait(watched, timeout=.012, return_when=FIRST_COMPLETED)


def _parallel_inputs(viewport, pencil, request, checkpoint, pool, tokens, prepared, prepare_paint=None):
    """Keep one owned partition until its early and final consumers have finished."""
    clock = perf_counter()
    parts, geometry = request.parts, request.geometry
    object_view = pencil('object_view')
    parents = Future()
    future = None
    stop = Event()
    native_ticket = tokens.create()

    def parent_checkpoint():
        if stop.is_set():
            raise pencil('phase_jobs').PhaseCancelled('Viewport Object partition cancelled')

    def receive_parents(value):
        parts['object_parent_ready_ns'] = perf_counter_ns()
        parts['object_parent_ready_ms'] = (perf_counter() - clock) * 1000
        parents.set_result(value)

    def classify():
        started = perf_counter()
        from .capture_prepare import active_batch
        captured = getattr(geometry, 'capture_prepare', None)
        token = active_batch.set(captured)
        try:
            return object_view.classify_render(prepared.payload, parent_checkpoint, receive_parents)[0]
        finally:
            active_batch.reset(token)
            if captured is not None:
                parts.update(captured.projection_receipt())
            parts['object_ms'] = (perf_counter() - started) * 1000
            parts['object_done_ms'] = (perf_counter() - clock) * 1000

    try:
        future = pool.submit(native_ticket.run, classify)
        parts['world_start_ns'] = perf_counter_ns()
        _world_sources(pencil, request, checkpoint)
        parts['world_end_ns'] = perf_counter_ns()
        if prepare_paint is not None:
            start = perf_counter()
            parts['paint_prepare_start_ms'] = (start - clock) * 1000
            prepare_paint()
            parts['paint_prepare_end_ms'] = (perf_counter() - clock) * 1000
        if request.chain_inputs is not None and request.frame.chain_phase is None:
            partition = _await_worker(future, checkpoint, parents=parents)
            parts['chain_start_ms'] = (perf_counter() - clock) * 1000
            parts['chain_start_ns'] = perf_counter_ns()
            phase = _phase_from_parents(viewport, request, partition, checkpoint)
            parts['chain_end_ms'] = (perf_counter() - clock) * 1000
            parts['chain_end_ns'] = perf_counter_ns()
        else:
            phase = _phase_from_parents(viewport, request, None, checkpoint)
        partition = _await_worker(future, checkpoint)
        geometry.object_partition = (prepared.stamp, partition)
        parts['object_chain_overlap_ms'] = max(0., min(parts.get('chain_end_ms', 0.), parts['object_done_ms'])
                                              - parts.get('chain_start_ms', parts['object_done_ms']))
        return phase
    finally:
        stop.set()
        native_ticket.cancel()
        if future is not None and not future.done():
            wait((future,))


def compute_view(viewport, pencil, request, checkpoint, *, object_pool=None, tokens=None, paint_pool=None):
    if paint_pool is None or request.paint_revision is None:
        return _compute_view(viewport, pencil, request, checkpoint, object_pool, tokens)
    from .paint_task import PaintTask
    task = PaintTask(paint_pool, request.paint_revision, request.frame, request.parts,
                     pencil('phase_jobs').PhaseCancelled)
    try:
        return _compute_view(viewport, pencil, request, checkpoint, object_pool, tokens, task)
    finally:
        task.close()


def _compute_view(viewport, pencil, request, checkpoint, object_pool, tokens, paint_task=None):
    """Pure array work in one request. The main thread owns Blender and Vulkan."""
    frame, parts = request.frame, request.parts
    geometry = frame.geometry
    object_view = pencil('object_view')
    parts['parallel_frame_inputs'] = False
    inputs_work = ((request.need_intersections and not hasattr(geometry, 'intersection_sources'))
                   or (request.chain_inputs is not None and frame.chain_phase is None))
    prepared = None
    if object_pool is not None and inputs_work:
        started = perf_counter()
        prepared = consume(object_view.prepare_input_steps(
            geometry, frame.plan, frame.view, frame.projection, frame.width, frame.height,
            frame.perspective, pixel_scale=frame.scale, readonly=True), checkpoint)
        parts['object_prepare_ms'] = (perf_counter() - started) * 1000

    paint = None
    early_paint = paint_task is None and environ.get('TOON_VIEWPORT_EARLY_PAINT') == '1'

    def prepare_paint():
        nonlocal paint
        prep = pencil('paint_preparation').prepare
        paint = prep(geometry, frame.plan, frame.scale, frame.settings, checkpoint)

    if prepared is not None and prepared.payload is not None:
        parts['parallel_frame_inputs'] = True
        phase = _parallel_inputs(viewport, pencil, request, checkpoint, object_pool, tokens, prepared,
                                 prepare_paint if early_paint else None)
    else:
        _world_sources(pencil, request, checkpoint)
        started = perf_counter()
        if prepared is not None:
            partition = prepared.cached
        elif object_pool is not None and inputs_work:
            partition = None
        else:
            partition = consume(object_view.prepare_steps(
                geometry, frame.plan, frame.view, frame.projection, frame.width, frame.height,
                frame.perspective, pixel_scale=frame.scale, checkpoint=checkpoint), checkpoint)
        parts['object_ms'] = (perf_counter() - started) * 1000
        phase = _phase_from_parents(viewport, request, partition, checkpoint)

    if paint_task is not None:
        paint = paint_task.finish(_await_worker, checkpoint)
    started = perf_counter()
    profile = nullcontext()
    if environ.get('TOON_AUDIT_STYLE_SECTIONS') == '1':
        from ..author_job.style_profile.sections import measure
        parts['style_sections'] = {}
        profile = measure(parts['style_sections'])
    with profile:
        result, object_partition = pencil('style_job').compute_style(
            replace(frame, chain_phase=phase, paint_preparation=paint), checkpoint)
    parts['style_ms'] = (perf_counter() - started) * 1000
    return result, phase, object_partition, getattr(geometry, 'intersection_sources', None)


def rewrite_update(source):
    """Replace two marked scheduling blocks in the pinned 57 method only."""
    import textwrap

    source = textwrap.dedent(source)
    if environ.get('TOON_AUDIT_WORKER_DEADLINE') == '1':
        release_check = 'if not self.navigation_release.ready(self.request, now, now-self.change_time, _IDLE_SECONDS):'
        if source.count(release_check) != 1:
            raise RuntimeError('Native navigation release boundary changed')
        source = source.replace(release_check,
            "if not self._trial_settle_ready(now, _IDLE_SECONDS, settings.style_mode=='PRESET' and "
            "self.effective_plan is not None and self.geometry is not None and self.geometry_epoch==epoch "
            "and self.geometry_members==capture_members):")
    source_start = "    plan=self.effective_plan if settings.style_mode=='PRESET' else None\n"
    preparation_end = '        else:\n            started=time.perf_counter()\n            segments,supports='
    upload = "    ready,_=self._advance('render_preparation',context)\n"
    if source.count(source_start) != 1 or source.count(preparation_end) != 1 or source.count(upload) != 1:
        raise RuntimeError('Frozen viewport scheduling boundary changed')
    start = source.index(source_start)
    end = source.index(preparation_end, start)
    scheduling = '''    plan=self.effective_plan if settings.style_mode=='PRESET' else None
    scale=min(1.,2048/max(width,height));rw,rh=max(1,round(width*scale)),max(1,round(height*scale))
    matrix=rv3d.perspective_matrix.copy()
    if self.render_preparation is None:
        if settings.style_mode=='PRESET':
            if self.style_preparation is None:
                inputs=frozen['chain'] if frozen else (_chain_inputs(context.scene,plan) if plan is not None else None)
                self.style_preparation=self._trial_author_job(plan, rv3d.view_matrix.copy(), matrix,
                    rv3d.is_perspective, rw, rh, scale, settings, inputs)
            ready,result=self._advance('style_preparation',context)
            if not ready:return False
            self.pending_layers,self.pending_style_report=result
            self.pending_projected=np.empty((sum(len(layer['projected']) for layer in self.pending_layers),2,3),np.float32)
            world=None;supports=np.empty((0,2),np.float32)
'''
    source = source[:start] + scheduling + source[end:]
    return source.replace(upload, '    ready,_=self._trial_upload(context)\n')


@contextmanager
def install(viewport, pencil, adapter):
    from ..core_bridge import install as install_core

    state_type = viewport.State
    release_type = pencil('navigation_release').NavigationRelease
    from ..viewport.settle_job.worker_deadline import await_latest, invalidate, may_submit, wait_until_quiet, worker_deadline
    cancelled = pencil('phase_jobs').PhaseCancelled
    worker_gate_enabled = environ.get('TOON_AUDIT_WORKER_DEADLINE') == '1'
    object_pool = None
    paint_pool = None
    wrote = []
    public = deque(maxlen=64)

    def patch(owner, name, replacement):
        wrote.append((owner, name, getattr(owner, name, None), hasattr(owner, name)))
        setattr(owner, name, replacement)

    def ready(navigation, request, now, age, idle):
        if not navigation.tracking:
            return age >= idle
        if navigation.quiet_request != request:
            navigation.quiet_request, navigation.quiet_since = request, now
            return False
        if now - navigation.quiet_since < idle:
            return False
        navigation.tracking = False
        return True

    def trial_settle_ready(state, now, idle, eligible):
        return may_submit(state, now, idle, eligible) or state.navigation_release.ready(
            state.request, now, now - state.change_time, idle)

    original_cancel = state_type.cancel_view_work

    def cancel_view_work(state):
        invalidate(state)
        return original_cancel(state)

    def trial_upload(state, context):
        started = perf_counter()
        try:
            return True, consume(state.render_preparation, lambda: None)
        finally:
            state.render_preparation = None
            state.work_progress = None
            elapsed = perf_counter() - started
            state.work_compute_seconds += elapsed
            state.work_max_step = max(state.work_max_step, elapsed)
            if public and public[-1]['state_id'] == id(state) and public[-1]['request'] == state.request:
                public[-1]['upload_submit_ms'] = elapsed * 1000
                public[-1]['native_after_upload'] = dict(runtime.metrics)

    def trial_author_job(state, plan, view, matrix, perspective, width, height, scale, settings, inputs):
        if plan is None:
            raise ValueError('The real-author prototype requires a valid toon preset')
        started = perf_counter()
        frame = pencil('style_job')._frame_snapshot(
            state.geometry, plan, view, matrix, perspective, width, height, scale, settings,
            getattr(state, '_line_boil_active', False), state.chain_phase, state.map_amounts, state.dash_patterns,
            viewport.compact_raster_enabled(), True)
        need_intersections = (settings.intersection_enabled and pencil('intersection_strokes')._plan(plan) is not None)
        parts = dict(state_id=id(state), request=state.request, frame=list(state.key[8]), scene_epoch=state.geometry_epoch,
                     geometry_id=id(state.geometry), native_at_submit=dict(runtime.metrics),
                     owning_thread_snapshot_ms=(perf_counter() - started) * 1000)
        controller = getattr(runtime, 'viewport_capture_prepare', None)
        context = viewport.bpy.context
        capture = (controller.take(state, context, plan)
                   if controller is not None and object_pool is not None else None)
        if capture is not None:
            frame.geometry.capture_prepare_rows = tuple(capture.rows)
            frame.geometry.capture_prepare = capture
        if paint_pool is not None and environ.get('TOON_VIEWPORT_REVISION_PAINT') == '1':
            revision = state._paint_revision
            if revision is None or not revision.represents(plan, scale):
                revision = state._paint_revision = pencil('paint_revision').RevisionPaint(plan, scale)
        else:
            revision = state._paint_revision = None
        request = FrameRequest(frame, inputs, need_intersections, parts, revision)
        retired = Event()
        deadline = worker_deadline(state) if worker_gate_enabled else None
        origin = viewport._reset_epoch, state.key, state.request
        geometry = state.geometry
        scheduler = viewport._phase_manager()
        request_token = tokens.create()
        ticket = pending_marks = None

        def operation(data, checkpoint):
            start = perf_counter()
            wait_until_quiet(deadline, retired, checkpoint, cancelled)
            if deadline is not None:
                parts['quiet_wait_ms'] = (perf_counter()-start)*1000
            with runtime.frame_plan_scope():
                return compute_view(viewport, pencil, data, checkpoint, object_pool=object_pool,
                                    tokens=tokens, paint_pool=paint_pool)

        def run(data, checkpoint):
            return request_token.run(operation, data, checkpoint)

        def still_current():
            return (state.phase_ticket == ticket and state.geometry is geometry
                    and (viewport._reset_epoch, state.key, state.request) == origin)

        run.__name__ = 'compute_view'
        try:
            ticket = scheduler.request(state.phase_owner, run, request)
            state.phase_ticket = ticket
            pending_marks = (*origin, geometry, viewport._state_key(context), context.space_data.shading.type, ticket)
            state._pending_author_marks = pending_marks
            result, phase, object_partition, intersection_sources = yield from await_latest(
                scheduler, state.phase_owner, ticket, still_current, cancelled)
            state.chain_phase = phase
            state.phase_token = origin if phase is not None else None
            if object_partition is not None:
                geometry.object_partition = object_partition
            if intersection_sources is not None:
                geometry.intersection_sources = intersection_sources
            parts['native_at_completion'] = dict(runtime.metrics)
            public.append(parts)
            return result
        finally:
            if pending_marks is not None and state._pending_author_marks is pending_marks:
                state._pending_author_marks = None
            retired.set()
            request_token.cancel()
            if capture is not None:
                controller.retire(capture)
            if ticket is not None and state.phase_ticket == ticket:
                scheduler.cancel(state.phase_owner)
                state.phase_ticket = None

    with install_core(pencil, adapter) as runtime, ExitStack() as extra:
        if environ.get('TOON_OUTLINE_VIEW_OVERLAP', '1') == '1':
            object_pool = extra.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix='toon-view-object'))
        paint_pool = extra.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix='toon-view-material'))
        if environ.get('TOON_AUDIT_STYLE_SECTIONS') == '1':
            from ..author_job.style_profile.sections import install as profile_sections
            profile_sections(pencil, extra)
        if environ.get('TOON_AUDIT_VIEWPORT_ROUTES') == '1':
            from unittest.mock import patch as scoped_patch
            style = pencil('style_job')
            base_build = style.build_layers_steps

            def build_with_native_routes(*args, **kwargs):
                if kwargs.get('compact_source_alpha') and kwargs.get('_native_routed') is None:
                    kwargs['_native_routed'] = pencil('native_routed').create()
                return base_build(*args, **kwargs)

            extra.enter_context(scoped_patch.object(style, 'build_layers_steps', build_with_native_routes))
        tokens = RequestPool(runtime.dll, pencil('phase_jobs').PhaseCancelled)
        original_stop = viewport._stop_phase_jobs

        def stop_jobs():
            tokens.cancel_outstanding()
            return original_stop()

        code = rewrite_update(getsource(state_type.update))
        body = {}
        exec(compile(code, '<frozen-57 viewport scheduling trial>', 'exec'), vars(viewport), body)
        patch(state_type, 'update', body['update'])
        patch(state_type, '_trial_author_job', trial_author_job)
        patch(state_type, '_trial_upload', trial_upload)
        patch(state_type, '_trial_settle_ready', trial_settle_ready)
        if worker_gate_enabled:
            patch(state_type, 'cancel_view_work', cancel_view_work)
        patch(viewport, '_IDLE_SECONDS', .045)
        patch(release_type, 'ready', ready)
        patch(viewport, '_stop_phase_jobs', stop_jobs)
        try:
            yield runtime, public
        finally:
            tokens.close_admission()
            for owner, name, value, present in reversed(wrote):
                if present:
                    setattr(owner, name, value)
                else:
                    delattr(owner, name)

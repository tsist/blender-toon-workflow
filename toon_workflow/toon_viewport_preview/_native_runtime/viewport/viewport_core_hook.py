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


def _phase_from_parents(viewport, request, partition, checkpoint, join=None):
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
        # Only the live chain metric may extend behind-eye endpoints.
        # Actual stroke projection and the output job keep their own clipping.
        if frame.perspective:
            payload['viewport_chain_metric'] = True
        chain = viewport.chain_compute
        if join is None:
            phase = chain.compute_snapshot(payload, checkpoint)
        else:
            joined = False
            def complete():
                nonlocal joined
                checkpoint()
                ready = join()
                if ready is not None:
                    for row in payload['meshes']:
                        if 'edge_predicates' in row:
                            index = row['mesh_index']
                            row['edge_predicates'].update(object_parent=ready['parents'][index],
                                                           object_open=ready['opened'][index])
                checkpoint()
                joined = True
            if payload['plan'].get('line_batches') and not payload.get('include_dash_metric'):
                token = chain._pending_masks.set((payload, complete))
                try:
                    phase = chain.compute_snapshot(payload, checkpoint)
                    if not joined:
                        raise RuntimeError('Detached line job did not receive object masks')
                finally:
                    chain._pending_masks.reset(token)
            else:
                complete()
                phase = chain.compute_snapshot(payload, checkpoint)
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
        tape=pencil('tape')
        flag=tape.object_scope.set(bool(tape.lib and pencil('stream_index').lib and request.frame.compact_brush_records))
        token = active_batch.set(captured)
        try:
            with pencil('_object_core.analytic_visibility').live_projection():
                return object_view.classify_render(prepared.payload, parent_checkpoint, receive_parents)[0]
        finally:
            active_batch.reset(token)
            tape.object_scope.reset(flag)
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
            # Only this request writes the wrapper-local predicate cache.
            # Object classification reads its own immutable array snapshots.
            def edge_checkpoint():
                checkpoint()
                if future.done():
                    future.result()
            if environ.get('TOON_VIEWPORT_SHARED_EDGES','1')=='1':
                start=perf_counter()
                parts['view_edge_rows']=pencil('edge_sources').prepare_live_edges(request.frame,edge_checkpoint)
                parts['view_edge_ms']=(perf_counter()-start)*1000.
            def join():
                parts['chain_join_ms'] = (perf_counter() - clock) * 1000
                return _await_worker(future, checkpoint, parents=parents)
            parts['chain_start_ms'] = (perf_counter() - clock) * 1000
            parts['chain_start_ns'] = perf_counter_ns()
            phase = _phase_from_parents(viewport, request, None, edge_checkpoint, join)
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



class _IXWindow:
    mode = 'run'

    def __init__(self,pencil,request,pool,tokens,task):
        self.pencil,self.request,self.pool,self.tokens,self.task=pencil,request,pool,tokens,task
        self.parts=request.parts
        self.stop=Event()
        self.ticket=self.future=self.output=None
        self.start=self.serial=self.calls=self.used=self.wait_ns=0
        self.reason='no_stage'
        self.cancelled=pencil('phase_jobs').PhaseCancelled

    def stage(self,staged):
        if self.start:
            self.reason='duplicate_stage'
            self.stop.set()
            return
        self.start=True
        try:
            f=self.request.frame
            if not self.request.need_intersections: return self.decline('disabled')
            if not f.compact_source_alpha: return self.decline('expanded_alpha')
            if self.task is None or not self.task.future.done(): return self.decline('paint_pending')
            if not self.pool or not self.tokens: return self.decline('no_executor')
            if environ.get('TOON_AUDIT_VIEWPORT_ROUTES')!='1': return self.decline('legacy_route')
            if not getattr(f.geometry,'intersection_sources',None): return self.decline('no_sources')
            if any(ix['status']['state']=='pending' for sub,ix in staged): return self.decline('pending')
            paint=self.task.future.result()
            if not paint.lines or len(paint.lines)!=len(staged):return self.decline('line_count')
            if any(type(row[2]) is not bool for row in paint.lines):return self.decline('visibility')
            if not self.pencil('chain_compute')._phase_ix_merge:return self.decline('no_merge')
            self.reason='eligible'
            if self.mode!='clock': self.submit(f,paint,staged)
        except self.cancelled:
            raise
        except Exception as err:
            self.decline('stage_'+type(err).__name__)

    def decline(self,reason):
        self.reason=reason

    def paint(self,fn,*args,**kw):
        self.calls+=1
        item=None
        if self.mode!='clock' and self.future is not None:
            item=self.fetch(args,kw)
        if item is not None and self.mode=='run':
            return self.adopt(item,args,kw)
        result=yield from fn(*args,**kw)
        if item is not None:self.compare(item,args,kw,result)
        return result

    def close(self):
        self.stop.set()
        if self.ticket is not None:self.ticket.cancel()
        if self.future is not None:
            self.future.cancel()
            if not self.future.done():wait((self.future,))
        # No detached references after the owner joins.
        self.output=self.ticket=self.future=self.request=self.task=self.pool=None
        self.paint_inputs=self.phase=None


    def submit(self,f,paint,staged):
        import numpy as np
        from contextvars import Context
        from types import SimpleNamespace
        from copy import copy
        from ..._playback_memory import physical_memory
        if len(staged)>32 or not f.settings.intersection_enabled:return self.decline('line_limit')
        if f.dash_patterns and any(self.pencil('strokes')._dash_for(f.dash_patterns,a,f.scale)
                                   for a in f.dash_patterns):return self.decline('dash')
        if (physical_memory()[1] or 0)<1024**3:return self.decline('memory')
        if not 0<len(f.geometry.intersection_sources['world'])<=65536:return self.decline('sources')
        chain=self.pencil('chain_compute')
        scope=chain._ix_p_contact
        request=scope.get()
        if (request is None or request.support is None or request.mode!='phase' or
            not request.matches(f.geometry.intersection_sources,f.geometry.meshes,f.view,f.perspective)):
            return self.decline('contact')
        merged=chain._phase_ix_merge([ix['lookup'] for _,ix in staged])
        if not hasattr(merged,'routes') or not 0<len(merged)<=65536:return self.decline('routes')
        enabled=sorted({a for _,ix in staged for a in ix['enabled_actuals']})
        phase=dict(intersection=merged,intersection_enabled_actuals=enabled,intersection_status=dict(state='ready'))
        # No callbacks, future handles, capture controller or mutable boundary
        # predicate dictionaries enter this job. The contact handle is held
        # strongly until all read-only gathers finish, including cancellation.
        meshes=tuple(SimpleNamespace(**{k:getattr(m,k) for k in ('name','triangle_polygons','face_material_names',
                    'selector_meta','holdout','layers','triangles','triangle_loops') if hasattr(m,k)})
                     for m in f.geometry.meshes)
        geometry=SimpleNamespace(meshes=meshes,intersection_sources=f.geometry.intersection_sources)
        private=replace(f,geometry=geometry,chain_phase=phase,paint_preparation=paint)
        contact=copy(request)
        support=copy(request.support)
        support.rows=dict(support.rows)
        support.decisions=dict(support.decisions)
        support.size=8*1024**2
        table=copy(support.table)
        table._eligible=dict(table._eligible)
        table._matches=dict(table._matches)
        table.supports=[copy(x) for x in table.supports]
        table._mask_budget=table._mask_bytes
        support.table=table
        support.paint=True
        contact.mode='paint'
        contact.support=support
        self.paint_inputs=paint
        self.phase=phase
        self.columns=self.pencil('source_alpha_columns')
        self.errors=np.geterr()
        self.ticket=self.tokens.create()
        self.future=self.pool.submit(Context().run,self.ticket.run,_ix_p_work,
            private,scope,contact,self.stop,self.cancelled,self.errors,self.columns,
            self.pencil('native_routed').create,self.pencil('intersection_strokes').add_layers_steps,
            self.pencil('_object_core.analytic_visibility').live_projection)
        self.reason='sent'

    def fetch(self,args,kw):
        if self.reason not in ('sent','adopt','equal'):return None
        check=kw['checkpoint']
        check()
        try:
            if self.output is None:
                self.output=_await_worker(self.future,check)
            index=self.calls-1
            line,plan,visible=self.paint_inputs.lines[index]
            f=self.request.frame
            geo,current,view,projection,perspective,width,height,scale,settings,buckets=args
            actual=kw['chain_phase']
            roles=self.phase['intersection'].routes
            ready=actual['intersection'].routes
            if (geo is not f.geometry or settings is not f.settings or view is not f.view or projection is not f.projection
                or (perspective,width,height,scale)!=(f.perspective,f.width,f.height,f.scale)
                or current['raw'] is not plan['raw'] or current.get('viewport_intersection_plan') is not plan.get('viewport_intersection_plan')
                or current['_line_function_visibility']!=visible or not current['_native_routed']
                or kw['_effects'] is not self.paint_inputs.effects or kw['map_amounts'] is not f.map_amounts
                or kw['dash_patterns'] is not f.dash_patterns or kw['allow_capture']
                or kw['include_provenance']!=_ix_provenance(f,plan,visible,self.paint_inputs.effects)
                or actual['intersection_status']['state']!='ready'
                or actual['intersection_enabled_actuals']!=self.phase['intersection_enabled_actuals']
                or len(roles)!=len(ready) or any(ready.get(k) is not v for k,v in roles.items())):
                return self.decline('changed')
            result,rows,private=self.output[index]
            master=current['_source_alpha_curves']
            draft,joined=_ix_rebind(self.columns,master,private,rows,check)
            # Prepare a complete replacement before touching either public table.
            lengths={k:len(v) for k,v in buckets.items()}
            target=dict(buckets)
            for key,seq in joined.items():target[key]=[*target.get(key,()),*seq]
            check()
            return result,master,draft,target,lengths
        except self.cancelled:
            raise
        except Exception as err:
            self.decline('fetch_'+type(err).__name__)

    def adopt(self,item,args,kw):
        result,master,draft,target,_=item
        kw['checkpoint']()
        master.rows,master._codes=draft.rows,draft._codes
        args[-1].update(target)
        self.used+=1
        self.reason='adopt'
        return result

    def compare(self,item,args,kw,result):
        expected,master,draft,target,lengths=item
        check=kw['checkpoint']
        try:
            if len(master.rows)!=len(draft.rows) or any(a.original is not b.original
                    for a,b in zip(master.rows,draft.rows)):raise ValueError('curves')
            actual=args[-1]
            if list(target)!=list(actual):raise ValueError('bucket order')
            _ix_equal(expected,result,self.columns,check)
            for k in target:
                n=lengths.get(k,0)
                _ix_equal(target[k][n:],actual[k][n:],self.columns,check)
            self.used+=1
            self.reason='equal'
        except self.cancelled:
            raise
        except Exception as err:
            self.decline('mismatch_'+type(err).__name__)


def _ix_provenance(frame,plan,visibility,effects):
    return bool(frame.include_provenance or effects or visibility or 'line_functions' in plan['raw']['request'])


def _ix_p_work(frame,scope,contact,stop,cancelled,errors,columns,create,draw,projection):
    import numpy as np
    def check():
        if stop.is_set():raise cancelled('Detached intersection paint cancelled')
    check()
    prior=scope.set(contact)
    try:
        with projection(), np.errstate(**errors):
            native=create()
            if not native:raise ValueError('native')
            base=native.solid_route
            remaining=131072
            def bounded(*args):
                nonlocal remaining
                check()
                count,brush=len(args[0]),args[4]
                knots,_,w,_,a=native.prepared_curves(brush)
                midpoint=(len(w) and brush['width_map'] is not None) or (len(a) and brush['alpha_map'] is not None)
                remaining-=count*max(1,len(knots)-1)*(2 if midpoint else 1)
                if remaining<0:raise MemoryError('speculative stroke budget')
                result=base(*args)
                if result[0] is None:raise ValueError('serial fallback')
                return result
            native.solid_route=bounded
            try:
                output=[]
                paint=frame.paint_preparation
                shared={}
                for _,plan,visible in paint.lines:
                    check()
                    rows={}
                    private=columns.Curves()
                    local=dict(plan,_line_function_visibility=visible,_source_alpha_curves=private,_native_routed=native)
                    seq=draw(frame.geometry,local,frame.view,frame.projection,frame.perspective,
                        frame.width,frame.height,frame.scale,frame.settings,rows,allow_capture=False,
                        include_provenance=_ix_provenance(frame,plan,visible,paint.effects),
                        chain_phase=frame.chain_phase,map_amounts=frame.map_amounts,dash_patterns=frame.dash_patterns,
                        dash_budget=dict(sources=0,intervals=0,styled=0),checkpoint=check,
                        _effects=paint.effects,_support_cache=shared)
                    report=consume(seq,check)
                    output.append((report,rows,private))
                return output
            finally:
                del native.solid_route
    finally:
        scope.reset(prior)


def _ix_rebind(columns,master,source,buckets,check):
    import numpy as np
    if type(master) is not columns.Curves:raise TypeError('registry')
    draft=columns.Curves()
    draft.rows=list(master.rows)
    draft._codes=dict(master._codes)
    mapping=[]
    for row in source.rows:
        check()
        key=id(row.original)
        if key not in draft._codes:
            draft._codes[key]=len(draft.rows)
            draft.rows.append(row)
        mapping.append(draft._codes[key])
    remap=np.asarray(mapping,dtype=np.int32)
    joined={}
    for k,items in buckets.items():
        joined[k]=[]
        for layer in items:
            check()
            refs=layer.get('alpha_references')
            if refs is not None:
                if (type(refs) is not columns.References or refs.curves is not source
                        or refs.codes.dtype!=np.int32 or refs.codes.shape!=(len(refs),)
                        or (len(refs) and (refs.codes.min()<0 or refs.codes.max()>=len(mapping)))):
                    raise ValueError('unbound alpha references')
                layer=dict(layer,alpha_references=replace(refs,curves=master,codes=remap[refs.codes]))
            elif len(layer['projected']):raise ValueError('legacy references')
            joined[k].append(layer)
    return draft,joined


def _ix_equal(x,y,columns,check):
    import numpy as np
    check()
    if x is y:return
    if type(x) is not type(y):raise TypeError('type')
    if isinstance(x,np.ndarray):
        if x.dtype!=y.dtype or x.shape!=y.shape or x.tobytes()!=y.tobytes():raise ValueError('column')
    elif isinstance(x,columns.References):
        if x.curves is not y.curves:raise ValueError('registry')
        for field in ('xy','maps','weights','phases','scales','codes'):
            _ix_equal(getattr(x,field),getattr(y,field),columns,check)
    elif type(x) is dict:
        if list(x)!=list(y):raise ValueError('keys')
        for k in x:_ix_equal(x[k],y[k],columns,check)
    elif type(x) in (tuple,list):
        for a,b in zip(x,y,strict=True):_ix_equal(a,b,columns,check)
    elif x!=y:raise ValueError('value')

def compute_view(viewport, pencil, request, checkpoint, *, object_pool=None, tokens=None, paint_pool=None):
    if paint_pool is None or request.paint_revision is None:
        return _compute_view(viewport, pencil, request, checkpoint, object_pool, tokens)
    from .paint_task import PaintTask
    task = PaintTask(paint_pool, request.paint_revision, request.frame, request.parts,
                     pencil('phase_jobs').PhaseCancelled)
    try:
        state=_IXWindow(pencil,request,paint_pool,tokens,task)
        scope=viewport.chain_compute._ix_p_context
        marker=scope.set(state)
        try:
            return _compute_view(viewport, pencil, request, checkpoint, object_pool, tokens, task)
        finally:
            scope.reset(marker)
            state.close()
    finally:
        task.close()


def _compute_view(viewport, pencil, request, checkpoint, object_pool, tokens, paint_task=None):
    var=pencil('material_arrays')._current_ai
    data=[{},0,0,0,0]
    index=pencil('stream_index')
    tape=pencil('tape')
    enabled=bool(tape.lib and index.lib and request.frame.compact_brush_records)
    scope=index.active.set(enabled)
    ticket=tape.begin(enabled)
    token=var.set(data)
    try:
        return _compute_base_ai(viewport,pencil,request,checkpoint,object_pool,tokens,paint_task)
    finally:
        var.reset(token)
        tape.current.reset(ticket)
        index.active.reset(scope)
def _compute_base_ai(viewport, pencil, request, checkpoint, object_pool, tokens, paint_task=None):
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
    if frame.compact_brush_records:
        started = perf_counter()
        layers, report = result
        result = pencil('drawing').prepare_live_layers(layers, geometry, viewport._live_ink_mode, checkpoint), report
        parts['detached_pack_ms'] = (perf_counter() - started) * 1000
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
    scale,rw,rh=_preview_dimensions(width,height)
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
        idle = state._settle_delay(idle)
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
        # Only this detached live frame receives the viewport coverage policy.
        # Never append preview-only fields to the saved plan or export jobs.
        # Redrawn strokes are resampled before coverage. Their shader reads
        # the ordinary per-triangle policy table, never packed live flags.
        if (not getattr(state, '_line_boil_active', False)
                and plan['raw']['request'].get('toon_line_raster_profiles')):
            profiles = viewport._preview_profiles(plan)
            if profiles:
                frame.geometry.live_profiles = profiles
                frame = replace(frame, include_provenance=True)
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
            with runtime.frame_plan_scope() as job, pencil('_object_core.analytic_visibility').live_projection():
                revision = data.paint_revision
                compiled = revision.ready_for(data.frame.plan, data.frame.scale) if revision else None
                if job is not None and compiled is not None:
                    job.borrow(data.frame.plan, compiled)
                    data.frame.geometry._live_brush_rules = compiled.neutral
                    data.parts['live_rules_reused'] = True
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

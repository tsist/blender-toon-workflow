"""Typed boundary and intersection domains for the disposable 57 prototype."""
import ctypes as ct
import importlib.util
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from .viewport.cancel_request.ticket import native_cancel_address


def _phase_ids(keys, live):
    # np.unique(axis=0) uses a structured lexicographic sort. Two
    # non-negative 32-bit labels fit in an unsigned word in the same order.
    if (live and len(keys) and keys.dtype.kind in 'iu'
            and int(keys.min()) >= 0 and int(keys.max()) <= 0xffffffff):
        packed = keys[:,0].astype(np.uint64)
        packed <<= 32
        packed |= keys[:,1].astype(np.uint64)
        vertices,codes = np.unique(packed,return_inverse=True)
        return len(vertices),codes.ravel()
    vertices,codes = np.unique(keys,axis=0,return_inverse=True)
    return len(vertices),codes.ravel()


def install(pencil, dll, stack, token, metrics):
    from unittest.mock import patch
    from .stream.style_hooks import _bind_legacy
    typed = pencil('array_phase')
    policy = pencil('_support.chain_policy')
    inter = pencil('intersection_phase_adapter')
    compute = pencil('intersection_chain_compute')
    native = pencil('native_chain')
    route = pencil('native_routed')
    # All legacy-ABI operations in this experiment resolve to the same module.
    walk = dll.walk_boundary
    walk.argtypes = [native._INDEX, native._INDEX, ct.c_int32, ct.c_int32,
                     native._INDEX, native._INDEX, native._INDEX, native._INDEX, native._CHECKPOINT]
    walk.restype = ct.c_int32
    stack.enter_context(patch.object(native, 'operation', lambda: walk))
    stack.enter_context(patch.object(typed, 'operation', lambda: walk))
    _bind_legacy(route, dll)
    stack.enter_context(patch.object(route, 'operation', lambda: dll))
    fn = dll.core_domain_phase
    ptr, integer, number = ct.c_void_p, ct.c_int, ct.c_double
    fn.argtypes = [integer,integer,ptr,ptr,ptr,integer,number,integer,number,number,integer,number,
                   ptr,ptr,ptr,ptr,ptr]
    fn.restype = integer
    metrics.update(domains=0, sources=0, fallback_domains=0, fallback_angle=0,
                   fallback_numeric=0, fallback_other=0, phase_kernel_s=0.0)
    def calculate(ends, ranks, points, nv, authored, canonical):
        norm = policy.checked_policy(authored)
        if norm['seam_tokens'] or not len(points):
            return None
        angle, degrees = norm['split_angle_degrees'], norm['line_direction_degrees']
        ux,uy = policy._direction_unit(degrees)[1] if degrees is not None else (0.,0.)
        arrays = [np.ascontiguousarray(ends, np.int32), np.ascontiguousarray(ranks, np.int32),
                  np.ascontiguousarray(points, np.float64)]
        phase = np.empty((len(points),2), np.float64)
        arc, active, counts = np.empty_like(phase), np.empty(len(points), np.bool_), np.empty(10,np.int32)
        start = perf_counter()
        rc = fn(len(points), nv, *(a.ctypes.data for a in arrays), int(canonical),
                -1. if angle is None else angle, int(degrees is not None), ux, uy,
                {'retained':0, 'clockwise':1, 'counterclockwise':2}[norm['closed_orientation']],
                norm['min_length_px'], native_cancel_address(token),
                *(a.ctypes.data for a in (phase,arc,active,counts)))
        metrics['phase_kernel_s'] += perf_counter()-start
        if rc == -1:
            raise pencil('phase_jobs').PhaseCancelled('Native chain request cancelled')
        if rc == 2:
            metrics['fallback_domains'] += 1
            reason = {1:'fallback_angle',2:'fallback_numeric'}.get(int(counts[0]),'fallback_other')
            metrics[reason] += 1
            return None
        if rc:
            raise RuntimeError(f'Native chain job incomplete ({rc})')
        chains,outputs,on,splits,flips,hidden,collapsed,tips,branches,flat = map(int,counts)
        metrics['domains'] += 1
        metrics['sources'] += len(points)
        stats = dict(input_sources=len(points),input_chains=chains,output_chains=outputs,active_chains=on,
                     suppressed_chains=outputs-on,split_output_chains=splits,reversed_chains=flips,
                     seam_token_rotations=0,source_spans=len(points),suppressed_sources=hidden)
        return SimpleNamespace(phase=phase,arc=arc,active=active,counts=stats,collapsed=bool(collapsed),
                               tips=tips,branches=branches,flat=flat,policy=norm)
    old_local = typed._local_domain
    old_policy = typed._linked_boundary_policy
    def boundary(local_native, local_walk, domain, checkpoint):
        checkpoint()
        value = calculate(domain.endpoint_codes, domain.source_rank, domain.xy, len(domain.vertex_names),
                          domain.policy,False)
        if value is None:
            return old_local(local_native,local_walk,domain,checkpoint)
        chains = range(value.counts['input_chains'])
        data = typed._result(chains, None, {}, len(domain.rows), domain.chord_sum,len(chains),
                             0.,value.tips,value.branches,value.flat)
        data['_native'] = value
        return data
    def finish_boundary(linked, ordinals, authored, *, include_arc, seam_anchor, checkpoint):
        if '_native' not in linked:
            return old_policy(linked,ordinals,authored,include_arc=include_arc,seam_anchor=seam_anchor,
                              checkpoint=checkpoint)
        v = linked['_native']
        if include_arc and v.collapsed:
            raise pencil('dash_splitter').DashPrecisionError('positive source length cannot advance finite prefix')
        checkpoint()
        # 57 consumers still require source-keyed Python objects at this boundary.
        return (v.phase.tolist(),v.active.tolist(),v.arc.tolist() if include_arc else None,
                dict(linker=linked['evidence'],counts=v.counts,policy=v.policy))
    stack.enter_context(patch.object(typed,'_local_domain',boundary))
    stack.enter_context(patch.object(typed,'_phase_local_fallback',old_local,create=True))
    stack.enter_context(patch.object(typed,'_linked_boundary_policy',finish_boundary))

    # Reuse the frozen selection and duplicate tie-breaker verbatim, replacing only
    # its materialization of string IDs and per-half-edge policy dictionaries.
    from . import _phase_recompile as helper
    live = pencil('_object_core.analytic_visibility')._live_projection
    def batch(reps, endpoints, rank, xy, forward, authored):
        keys = np.column_stack((np.repeat(rank[reps],2),endpoints[reps].ravel()))
        count,codes = _phase_ids(keys,live.get())
        points = xy[reps].copy()
        reverse = ~forward[reps]
        points[reverse] = points[reverse,::-1]
        value = calculate(codes,np.arange(len(reps),dtype=np.int32),points,count,authored,True)
        if value is None:
            return None
        delta = points[:,1]-points[:,0]
        return value, math.fsum(np.hypot(delta[:,0],delta[:,1]))
    drawing = helper.recompile(inter,'_drawing_sources',[
        ('actual_brush_id, channel, cooperation):','actual_brush_id, channel, cooperation, native_policy=None):'),
        ('    sources = []', '''    if native_policy is not None and len(representatives) <= 100000:
        calculated = _core(representatives, endpoints, domain_rank[mesh_inverse], xy, forward, native_policy)
        if calculated is not None:
            value, total = calculated
            packed = dict(_native=value, chains=None, xy_by_source=None, canonical_sum=total)
            return packed, range(len(representatives)), indices, forward, len(duplicate_rows)
    sources = []''')],{'_core':batch})
    replacement = helper.recompile(inter,'adapt_intersection_phase',[
        ('group_id, actual_brush_id, channel, cooperation)\n        canonical_map',
         'group_id, actual_brush_id, channel, cooperation, policy if gap_radius==0.0 else None)\n        canonical_map'),
        ('    topology = _build_declared_topology(','    topology = topology_sources if type(topology_sources) is dict else _build_declared_topology('),
        ('        ordinals = {sid: index for index, sid in enumerate(lengths)}',
         '''        if '_native' in phase_topology:
            v = phase_topology['_native']
            phases, masks, arcs, collapsed, counts = v.phase, v.active, v.arc, include_arc and v.collapsed, v.counts
        else:
            ordinals = {sid: index for index, sid in enumerate(lengths)}'''),
        ('''        phases, masks, arcs, collapsed, counts, _ = _linked_phase_spans(''',
         '''            phases, masks, arcs, collapsed, counts, _ = _linked_phase_spans('''),
        ('canonical_length_sum = math.fsum(lengths.values())',
         "canonical_length_sum = topology['canonical_sum'] if '_native' in topology else math.fsum(lengths.values())")],
         {'_drawing_sources':drawing})
    stack.enter_context(patch.object(compute,'adapt_intersection_phase',replacement))


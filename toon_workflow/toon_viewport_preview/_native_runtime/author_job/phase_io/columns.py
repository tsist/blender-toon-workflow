# SPDX-License-Identifier: GPL-3.0-or-later
"""Pass numerical boundary phases from native domains directly into brush batches."""

from collections.abc import Mapping
from dataclasses import dataclass
from inspect import getsource
from os import environ
from textwrap import dedent
from time import perf_counter
from unittest.mock import patch

import numpy as np


@dataclass(frozen=True, slots=True)
class RouteColumns:
    edges: np.ndarray
    phase: np.ndarray
    enabled: np.ndarray
    arc: np.ndarray | None

    def gather(self, edges):
        if np.array_equal(edges, self.edges):
            return self.phase, self.enabled, self.arc
        if not len(edges):
            return self.phase[:0], self.enabled[:0], self.arc[:0] if self.arc is not None else None
        indices = np.searchsorted(self.edges, edges)
        if np.any(indices == len(self.edges)) or not np.array_equal(self.edges[indices], edges):
            raise KeyError('Missing edge identity in boundary phase columns')
        arc = self.arc[indices] if self.arc is not None else None
        return self.phase[indices], self.enabled[indices], arc


class Lookup(Mapping):
    """The normal paint path reads a whole route. Individual keys remain inspectable."""

    __slots__ = ('routes', 'arcs', 'rows')

    def __init__(self, routes, arcs=False):
        self.routes = routes
        self.arcs = arcs
        self.rows = sum(len(route.edges) for route in routes.values())

    def __iter__(self):
        for prefix, route in self.routes.items():
            for edge in route.edges.tolist():
                yield (*prefix, edge)

    def __len__(self):
        return self.rows

    def __getitem__(self, key):
        phase, enabled, arc = self.routes[key[:-1]].gather(np.array([key[-1]], dtype=np.int64))
        if self.arcs:
            if arc is None:
                raise KeyError(key)
            return arc[0].tolist()
        return phase[0].tolist(), bool(enabled[0])

    def gather(self, prefix, edges):
        return self.routes[prefix].gather(edges)

    def materialize(self):
        rows = {}
        for prefix, route in self.routes.items():
            if self.arcs:
                rows.update(((*prefix, edge), span) for edge, span in zip(route.edges.tolist(), route.arc.tolist(), strict=True))
            else:
                rows.update(((*prefix, edge), (span, active)) for edge, span, active in zip(
                    route.edges.tolist(), route.phase.tolist(), route.enabled.tolist(), strict=True))
        return rows


class UnorderedRoute(ValueError):
    """Continue using the existing dictionary representation for an unusual route."""


def merge_boundary(parts):
    routes = {}
    arcs = False
    for part in parts:
        if not part:
            continue
        if not isinstance(part, Lookup) or any(key in routes for key in part.routes):
            # Mixed legacy inputs and duplicate prefixes retain historical last-writer semantics.
            merged = {}
            for candidate in parts:
                merged.update(candidate.materialize() if isinstance(candidate, Lookup) else candidate)
            return merged
        routes.update(part.routes)
        arcs = part.arcs
    return Lookup(routes, arcs) if routes else {}


def no_seam_controls(payload):
    controls = payload['controls']['brushes']
    owned = payload.get('owned_brush_chains', {})
    for actual, control in controls.items():
        if not control['boundary_enabled']:
            continue
        if (control['policy'].get('seam_tokens') != {} or control['max_gap_px'] != 0
                or owned.get(actual, {}).get('seam_anchor') is not None):
            return False
    return True


def _rewrite(stack, module, name, replacements):
    original = getattr(module, name)
    text = dedent(getsource(original))
    for old, new in replacements:
        if text.count(old) != 1:
            raise RuntimeError(f'Frozen phase column anchor changed: {module.__name__}.{name}')
        text = text.replace(old, new)
    scope = {}
    exec(compile(text, f'<author phase columns:{name}>', 'exec'), vars(module), scope)
    stack.enter_context(patch.object(module, name, scope[name]))
    return scope[name]


def install(pencil, stack, metrics, *, phase_frame=False):
    """Install after the shared DLL's existing chain hooks in the isolated process."""
    array_phase = pencil('array_phase')
    boundary = pencil('boundary_sources')
    compute = pencil('chain_compute')
    strokes = pencil('strokes')
    dash_splitter = pencil('dash_splitter')
    legacy_required = pencil('device_boundary').LegacyRequired
    baseline = array_phase.boundary_snapshot
    if phase_frame:
        from . import frame_boundary
    metrics.update(phase_io_column_rows=0, phase_io_column_routes=0, phase_io_paint_batches=0,
                   phase_io_route_columns_build=0, phase_io_route_columns_hit=0,
                   phase_io_legacy_slices=0, phase_io_legacy_short=0,
                   phase_io_domain_and_publication_seconds=0.)

    def route_mesh(mesh, frame, pose):
        # At most one set of derived arrays per mesh of this evaluated revision.
        # Group rules and competing-owner masks remain independent for each Line.
        view = frame['view']
        signature = (view.tobytes(), frame['perspective'])
        cached = {} if pose is None else pose.setdefault('_phase_io_route_mesh', {})
        previous = cached.get(mesh['mesh_index'])
        if previous is not None and previous[0] is mesh and previous[1] == signature:
            metrics['phase_io_route_columns_hit'] += 1
            return previous[2]
        source = pose.get('input', ()) if pose is not None else ()
        slot = mesh.get('input_position',-1)
        saved = source[slot].get('_live_facing') if 0<=slot<len(source) else None
        if (saved is not None and saved[0]==signature and saved[1] is mesh['normals']
                and saved[2] is mesh['centers'] and not saved[3].flags.writeable
                and saved[3].shape==(len(mesh['normals']),) and saved[3].dtype==np.bool_):
            facing=saved[3]
            metrics['live_facing_reuses']=metrics.get('live_facing_reuses',0)+1
        elif len(mesh['normals']):
            inverse = np.linalg.inv(view)
            facing = (np.einsum('ij,ij->i', mesh['normals'], inverse[:3, 3] - mesh['centers']) >= 0.0
                      if frame['perspective'] else mesh['normals'] @ inverse[:3, 2] >= 0.0)
        else:
            facing = np.empty(0, dtype=np.bool_)
        palette = np.asarray(mesh['face_material_palette'])
        indices = mesh['face_material_ids']
        names = np.broadcast_to(palette[:1], indices.shape) if len(palette) == 1 else palette[indices]
        inputs = boundary.source_routes.MeshArrays(mesh['name'], mesh['resolved_kinds'], mesh['counts'],
            mesh['faces0'], mesh['faces1'], names, facing, mesh.get('original_edge_count'), mesh['virtual_edges'],
            mesh.get('edge_predicates'), mesh.get('selector_meta'))
        # Large multicolor meshes can share view-facing only in the current 57
        # fallback. Do not retain a full expanded multi-megabyte text mask here.
        used = cached.get('_bytes', 0)
        retained = facing.nbytes + (0 if names.strides == (0,) else names.nbytes)
        if pose is not None and used + retained <= 48 * 1024 ** 2:
            cached[mesh['mesh_index']] = (mesh, signature, inputs)
            cached['_bytes'] = used + retained
        metrics['phase_io_route_columns_build'] += 1
        return inputs

    def build_columns(batches, domains, include_arc, checkpoint, walk, native_chain, reports):
        if not batches:
            return {}, {}
        start = perf_counter()
        count = sum(len(batch.edge) for batch in batches)
        phase = np.empty((count, 2), np.float64)
        enabled = np.empty(count, np.bool_)
        arc = np.empty_like(phase) if include_arc else None
        routes = {}
        for batch in batches:
            prefix = (batch.mesh, batch.group, batch.slot, batch.channel)
            if prefix in routes or (batch.edge[1:] <= batch.edge[:-1]).any():
                raise UnorderedRoute('boundary ordinal columns require unique ordered route IDs')
            selection = slice(batch.start, batch.start + len(batch.edge))
            routes[prefix] = selection, batch.edge
        queued = frame_boundary.current_request() if phase_frame else None
        for domain in domains:
            checkpoint()
            pending_report = dict(domain=domain.name) if queued is not None else None
            if queued is not None and queued.submit(domain, (phase, enabled, arc), pending_report, (native_chain, walk)):
                reports.append(pending_report)
                continue
            linked = array_phase._local_domain(native_chain, walk, domain, checkpoint)
            cached = linked.get('_native')
            if cached is None:
                spans, active, arcs, report = array_phase._linked_boundary_policy(
                    linked, range(len(domain.rows)), domain.policy, include_arc=include_arc,
                    seam_anchor=None, checkpoint=checkpoint)
            else:
                if include_arc and cached.collapsed:
                    raise dash_splitter.DashPrecisionError('positive source length cannot advance finite prefix')
                spans, active, arcs = cached.phase, cached.active, cached.arc
                report = dict(linker=linked['evidence'], counts=cached.counts, policy=cached.policy)
            phase[domain.rows], enabled[domain.rows] = spans, active
            if include_arc:
                arc[domain.rows] = arcs
            reports.append(dict(domain=domain.name, **report))
        if queued is None:
            for array in (phase, enabled, arc):
                if array is not None:
                    array.flags.writeable = False
        routes = {prefix: RouteColumns(edge, phase[selection], enabled[selection], arc[selection] if include_arc else None)
                  for prefix, (selection, edge) in routes.items()}
        if queued is not None:
            queued.seal((phase, enabled, arc))
            for route in routes.values():
                queued.seal((route.phase, route.enabled, route.arc))
        metrics['phase_io_column_rows'] += count
        metrics['phase_io_column_routes'] += len(routes)
        metrics['phase_io_domain_and_publication_seconds'] += perf_counter() - start
        return Lookup(routes), Lookup(routes, arcs=True) if include_arc else {}

    def gather_phase(phase, prefix, ids, requires_arc):
        lookup = phase['boundary']
        if isinstance(lookup, Lookup):
            try:
                spans, active, arcs = lookup.gather(prefix, ids)
            except KeyError:
                raise ValueError('Current source phase result is incomplete for the captured boundary') from None
            if requires_arc and arcs is None:
                raise ValueError('Full-source dash metric missing for captured boundary')
            metrics['phase_io_paint_batches'] += 1
            return spans, active, arcs[active] if requires_arc else None
        keys = [(*prefix, int(edge)) for edge in ids]
        if any(key not in lookup for key in keys):
            raise ValueError('Current source phase result is incomplete for the captured boundary')
        entries = [lookup[key] for key in keys]
        spans = np.asarray([entry[0] for entry in entries], np.float64)
        active = np.asarray([entry[1] for entry in entries], bool)
        arcs = None
        if requires_arc:
            arc = phase.get('boundary_arc', {})
            if any(key not in arc for key in keys):
                raise ValueError('Full-source dash metric missing for captured boundary')
            arcs = np.asarray([arc[key] for key in keys], np.float64)[active]
        return spans, active, arcs

    for module, name, helper in ((boundary, '_phase_io_route_mesh', route_mesh),
                                 (array_phase, '_phase_io_build', build_columns),
                                 (compute, '_phase_io_merge', merge_boundary),
                                 (strokes, '_phase_io_gather', gather_phase)):
        stack.enter_context(patch.object(module, name, helper, create=True))

    route_source = dedent(getsource(boundary.build_boundary_sources))
    route_start = route_source.index("            if len(mesh['normals']):")
    route_end = route_source.index('            routed = source_routes.select_plan', route_start)
    _rewrite(stack, boundary, 'build_boundary_sources', [
        (route_source[route_start:route_end], '            route_mesh = _phase_io_route_mesh(mesh, frame, _captured_rows)\n'),
    ])

    phase_source = dedent(getsource(baseline))
    phase_start = phase_source.index('    if batches:')
    phase_end = phase_source.index('    by_channel = Counter', phase_start)
    packed = _rewrite(stack, array_phase, 'boundary_snapshot', [
        (phase_source[phase_start:phase_end],
         '    lookup, arc_lookup = _phase_io_build(batches, domains, include_arc, checkpoint, walk, native_chain, reports)\n\n'),
    ])

    def boundary_snapshot(payload, meshes, pose, checkpoint, *, include_arc):
        if no_seam_controls(payload):
            try:
                return packed(payload, meshes, pose, checkpoint, include_arc=include_arc)
            except legacy_required as error:
                metrics['phase_io_legacy_slices'] += 1
                if str(error) == 'short domain uses legacy topology':
                    metrics['phase_io_legacy_short'] += 1
                raise
            except UnorderedRoute:
                pass
        metrics['phase_io_legacy_slices'] += 1
        return baseline(payload, meshes, pose, checkpoint, include_arc=include_arc)

    # chain_compute imports the boundary function by value. Pin both references.
    stack.enter_context(patch.object(array_phase, 'boundary_snapshot', boundary_snapshot))
    stack.enter_context(patch.object(compute, '_array_boundary_snapshot', boundary_snapshot))
    merge_sections = (
        "        for name in ('boundary', 'boundary_arc'):\n"
        "            if name in result:result[name] = _phase_io_merge([row[name] for row in results if name in row])\n"
    )
    original_update = "                if name in row:result[name].update(row[name])\n"
    replay_sections = "        for row in results:\n            for name in ('intersection','intersection_arc'):\n" + original_update
    if phase_frame:
        from .intersection_columns import install as install_intersection_columns
        install_intersection_columns(pencil, stack, metrics)
        stack.enter_context(patch.object(compute, '_phase_frame_flush', frame_boundary.flush_current, create=True))
        merge_sections = "        _phase_frame_flush()\n" + merge_sections
        merge_sections += (
            "        for name in ('intersection', 'intersection_arc'):\n"
            "            if name in result:result[name] = _phase_ix_merge([row[name] for row in results if name in row])\n"
        )
        replay_sections = "        for row in results:\n"
    _rewrite(stack, compute, 'compute_snapshot', [
        ("        for row in results:\n            for name in ('boundary','intersection','boundary_arc','intersection_arc'):\n" + original_update,
         merge_sections + replay_sections)
    ])

    routed = dedent(getsource(strokes._routed_mesh_steps))
    start = routed.index('            keys=[(mesh_index')
    end = routed.index('            if parameters.shape', start)
    arc_start = routed.index('            arcs=None', end)
    arc_end = routed.index('            fragments=yield from _styled_segments_steps', arc_start)
    routed_replacements = [
        (routed[start:end], "            parameters,active,arcs=_phase_io_gather(chain_phase,(mesh_index,group['id'],slot,channel),ids,dash_pattern is not None)\n"),
        (routed[arc_start:arc_end], ''),
    ]
    if environ.get('TOON_AUDIT_SELECTION_ROWS') == '1':
        from ...author_job.native_route_job import selected_routes

        def select_rows(*args, **kwargs):
            with selected_routes():
                return strokes.source_routes.select_plan(*args, **kwargs)

        stack.enter_context(patch.object(strokes, '_phase_io_select_rows', select_rows, create=True))
        routed_replacements.append(('routed=source_routes.select_plan(', 'routed=_phase_io_select_rows('))
    if environ.get('TOON_AUDIT_LAYER_STREAM') == '1':
        routed_replacements.append((
            '        if not policy_enabled:\n',
            '        if partition_on and not function_visibility:\n'
            '            sample_brush=dict(sample_brush,_native_cut_context=(row,mesh_index,channel,object_view.partition_for(plan,group,channel,object_partition)))\n'
            '        if not policy_enabled:\n',
        ))
    _rewrite(stack, strokes, '_routed_mesh_steps', routed_replacements)

    painting = dedent(getsource(strokes.build_layers_steps))
    start = painting.index('                        keys=[(mesh_index')
    end = painting.index('                        if parameters.shape', start)
    arc_start = painting.index('                        arcs=None', end)
    arc_end = painting.index('                        fragments=yield from _styled_segments_steps', arc_start)
    build_layers = _rewrite(stack, strokes, 'build_layers_steps', [
        ("                    lookup=chain_phase['boundary']\n", ''),
        (painting[start:end], "                        parameters,active,arcs=_phase_io_gather(chain_phase,(mesh_index,group['id'],slot,channel),ids,dash_pattern is not None)\n"),
        (painting[arc_start:arc_end], ''),
    ])
    # The detached viewport module imports the function by value. Point its own
    # normal background entry at the same implementation even if loaded early.
    stack.enter_context(patch.object(pencil('style_job'), 'build_layers_steps', build_layers))

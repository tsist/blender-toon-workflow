# SPDX-License-Identifier: GPL-3.0-or-later
"""Run the existing line policy on a validated, contiguous boundary input."""

from collections import Counter
import numpy as np

from .device_boundary import LegacyRequired, collect_domains, packed_walk
from .linker import _result, _zero_gap_walk_result
from .native_chain import operation
from .phase_adapter import _linked_boundary_policy


def _linked_domain(native, walk, domain, source_ids, checkpoint):
    steps, offsets, terminals, degrees = packed_walk(native, walk, domain, checkpoint)
    vertices = [(domain.name, name) for name in domain.vertex_names]
    source_order = sorted(range(len(source_ids)), key=source_ids.__getitem__)
    layout = (source_order, vertices, steps.tolist(), offsets.tolist(), terminals.tolist(), degrees.tolist())
    projected = [(tuple(left), tuple(right)) for left, right in domain.xy.tolist()]
    return _zero_gap_walk_result(source_ids, projected, domain.chord.tolist(), domain.chord_sum,
                                 layout, 0., checkpoint)


def _local_domain(native, walk, domain, checkpoint):
    """Apply policy by source row when the author has no named chain seams."""
    steps, offsets, terminals, degrees = packed_walk(native, walk, domain, checkpoint)
    ends = terminals.reshape(-1, 2)
    closed = (ends[:, 0] == ends[:, 1]) & (degrees[ends[:, 0]] == 2)
    tips = ends[~closed]
    tips_at_degree_one = degrees[tips] == 1
    tip_steps = np.column_stack((steps[offsets[:-1]], steps[offsets[1:] - 1]))[~closed]
    collapsed = domain.chord[tip_steps // 2] == 0
    source_count = len(steps)
    ordered = []
    sides = 'forward', 'reverse'
    for start in range(0, source_count, 256):
        checkpoint()
        ordered.extend(dict(source_id=half // 2, orientation=sides[half % 2])
                       for half in steps[start:start + 256].tolist())
    chains = []
    for i, (a, b) in enumerate(zip(offsets, offsets[1:])):
        if i % 256 == 0:
            checkpoint()
        chains.append(dict(chain_id=i, closed=bool(closed[i]), ordered_sources=ordered[a:b],
                           seam_node=domain.vertex_names[ends[i, 0]] if closed[i] else None))
    return _result(chains, domain.xy.tolist(), {}, source_count, domain.chord_sum,
                   len(chains), 0., int((tips_at_degree_one & ~collapsed).sum()),
                   int((~tips_at_degree_one).sum()), int((tips_at_degree_one & collapsed).sum()))


def boundary_snapshot(payload, meshes, pose, checkpoint, *, include_arc):
    from . import boundary_sources, native_chain

    walk = operation()
    if walk is None:
        raise LegacyRequired('bundled native chain unavailable')
    local_ids = all(row['policy'].get('seam_tokens') == {} for row in payload['controls']['brushes'].values()
                    if row['boundary_enabled'])
    batches, domains, metadata = collect_domains(boundary_sources.build_boundary_sources,
                                                  boundary_sources, payload, meshes, pose, checkpoint, local_ids=local_ids)
    if any(len(domain.rows) < 64 for domain in domains):
        raise LegacyRequired('short domain uses legacy topology')
    reports = []
    lookup = {}
    arc_lookup = {}
    enabled = metadata['source_selection']['enabled_actuals']
    if batches:
        hashes = []
        keys = []
        for batch in batches:
            for index in range(0, len(batch.edge), 256):
                checkpoint()
                part = slice(index, index + 256)
                if not local_ids:
                    hashes.extend('bndsrc1-' + bytes(value).hex() for value in batch.source_hash[part])
                keys.extend((batch.mesh, batch.group, batch.slot, batch.channel, edge)
                            for edge in batch.edge[part].tolist())
        n = len(keys)
        spans_by_row = [None] * n
        enabled_by_row = [False] * n
        arcs_by_row = [None] * n if include_arc else None
        for domain in domains:
            checkpoint()
            rows = domain.rows.tolist()
            if local_ids:
                linked = _local_domain(native_chain, walk, domain, checkpoint)
                ordinals = range(len(rows))
            else:
                domain_ids = [hashes[i] for i in rows]
                linked = _linked_domain(native_chain, walk, domain, domain_ids, checkpoint)
                ordinals = {sid: i for i, sid in enumerate(domain_ids)}
            spans, active, arcs, report = _linked_boundary_policy(
                linked, ordinals, domain.policy, include_arc=include_arc, seam_anchor=None, checkpoint=checkpoint)
            reports.append(dict(domain=domain.name, **report))
            for index, full_row in enumerate(rows):
                if index % 256 == 0:
                    checkpoint()
                spans_by_row[full_row] = spans[index]
                enabled_by_row[full_row] = active[index]
                if include_arc:
                    arcs_by_row[full_row] = arcs[index]
        for start in range(0, n, 256):
            checkpoint()
            sub = slice(start, start + 256)
            lookup.update((key, (span, keep)) for key, span, keep in
                          zip(keys[sub], spans_by_row[sub], enabled_by_row[sub]))
            if include_arc:
                arc_lookup.update(zip(keys[sub], arcs_by_row[sub]))

    by_channel = Counter({channel: 0 for channel in boundary_sources.CHANNELS})
    by_slot = Counter()
    by_mesh = Counter({str(mesh['mesh_index']): 0 for mesh in meshes})
    source_domains = set()
    count = 0
    for batch in batches:
        size = len(batch.edge)
        by_channel[batch.channel] += size
        by_slot[batch.slot] += size
        by_mesh[str(batch.mesh)] += size
        source_domains.add((batch.mesh, batch.group, batch.actual, batch.channel))
        count += size
    controls = payload['controls']['brushes']
    owned = payload.get('owned_brush_chains', {})
    summary = dict(meshes=len(meshes), groups=metadata['group_count'], domains=len(source_domains), sources=count,
                   by_channel=dict(by_channel), by_slot=dict(sorted(by_slot.items())), by_mesh=dict(by_mesh),
                   legacy_chains=None, linker_sources=count)
    result = dict(boundary=lookup, enabled_actuals=[key for key in controls if key in enabled], reports=reports,
                  source_summary=summary, weld=dict(native=metadata['weld'],
                    owned_exact_world_actuals=[key for key, rule in owned.items() if rule.get('weld_edges') is True]),
                  projection=metadata['projection'], source_selection=metadata['source_selection'],
                  qualification='autonomous enabled boundary phase only; current authors remain on owning thread')
    if include_arc:
        result['boundary_arc'] = arc_lookup
    checkpoint()
    return result

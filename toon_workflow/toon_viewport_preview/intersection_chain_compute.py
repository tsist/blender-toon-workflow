# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure owned-array intersection owner selection and caller-topology phase.

No bpy, RNA, GPU, brushes, curves or maps enter this module.  Owner/side rules
copy intersection_strokes' existing priority/front/least-facing algorithm.
"""
import numpy as np
from .intersection_phase_adapter import adapt_intersection_phase
from .ix_sources import channel_rows
from .intersection_ownership import support_context

_SOURCE_ARRAYS = ("world", "edges", "pair", "references", "supports")


def intersection_owners(data, meshes, compiled, view, perspective, checkpoint,
                        channel=None, *, _pose=None):
    """Return one channel of checked, priority-ordered support assignments."""
    context = support_context(_pose, data, meshes, view, perspective, checkpoint)
    return context.owners(compiled, (channel,), checkpoint)[channel]


def compute_intersection_phases(payload, checkpoint, *, _pose=None):
    """Return original-instance phase/active with an independent explicit IX gap."""
    include_arc=payload.get('include_dash_metric',False)
    if type(include_arc) is not bool:raise ValueError('include_dash_metric must be a boolean')
    controls = payload["controls"]["brushes"]
    requested = [actual for actual, row in controls.items() if row["intersection_enabled"]]
    empty = dict(lookup={}, enabled_actuals=[], requested_actuals=requested, reports=[])
    if include_arc:empty['arc_lookup']={}
    checkpoint()
    snapshot = payload.get("intersection", {})
    if not requested:
        return dict(empty, status=dict(state="disabled", reason="intersection chain controls off"))
    if not snapshot.get("global_enabled", False):
        return dict(empty, status=dict(state="disabled", reason="viewport intersection switch off"))
    compiled = snapshot.get("plan")
    if compiled is None:
        return dict(empty, status=dict(state="disabled", reason="no intersection request"))
    data = snapshot.get("sources")
    if data is None:
        return dict(empty, status=dict(state="pending", reason="intersection capture unavailable; not computed"))
    frame = payload["frame"]
    meshes = payload["meshes"]
    context = support_context(_pose, data, meshes, frame['view'], frame['perspective'], checkpoint)
    if compiled.get('channel_ownership'):
        channel_owners = context.owners(compiled, ('VISIBLE', 'HIDDEN'), checkpoint)
    else:
        channel_owners = None
        owner, side = context.owners(compiled, (None,), checkpoint)[None]
    runtime_groups = {row["id"]: row for row in payload["settings"]["groups"]}
    counts = [len(mesh["triangles"]) for mesh in meshes]
    lookup = {}
    if include_arc:arc_lookup={}
    enabled = []
    reports = []
    gap_by_actual = {}
    for gi, group in enumerate(compiled["groups"]):
        checkpoint()
        runtime = runtime_groups.get(group["id"])
        # Ownership is assigned before runtime/phase disables, exactly as in
        # the consumer: a disabled high-priority owner never falls to a lower one.
        if runtime is not None and not runtime["enabled"]:
            continue
        if channel_owners is None:
            ids, selected_sides = context.source_rows(owner, side, gi)
        for channel, channel_enabled, actual, unused_brush in channel_rows(group):
            checkpoint()
            if channel_owners is not None:
                owner, side = channel_owners[channel]
                ids, selected_sides = context.source_rows(owner, side, gi)
            control = controls.get(actual)
            if control is None or not control['intersection_enabled']:
                continue
            if actual not in enabled:
                enabled.append(actual)
            radius = control['intersection_max_gap_px'] * payload['pixel_scale']
            gap_by_actual[actual] = radius
            if not channel_enabled or payload["settings"]["visibility"] not in (channel, "BOTH"):
                continue
            if not len(ids):
                reports.append(dict(group_id=group["id"], actual_brush=actual,
                                    channel=channel, instances=0, max_gap_px=radius,
                                    status="no owned sources"))
                continue
            selected = {name: data[name][ids] for name in _SOURCE_ARRAYS}
            selected['_contact_source_indices'] = ids
            policy = dict(control["policy"])
            policy["min_length_px"] *= payload["pixel_scale"]
            result = adapt_intersection_phase(
                selected, group_id=group["id"], actual_brush_id=actual, channel=channel,
                full_mvp=frame["mvp"], width=frame["width"], height=frame["height"],
                mesh_count=len(meshes), mesh_triangle_counts=counts,
                endpoint_count=snapshot.get("endpoint_count"), policy=policy,
                max_gap_px=radius, checkpoint=checkpoint, include_arc=include_arc,
                _phase_only=True, _compact_policy=True)
            for ordinal, index in enumerate(ids):
                if ordinal % 256 == 0:
                    checkpoint()
                key = (group["id"], actual, channel, int(index))
                if key in lookup:
                    raise ValueError("Repeated intersection consumer lookup identity")
                lookup[key] = (tuple(float(value) for value in result["phase"][ordinal]),
                               bool(result["active"][ordinal]))
                if include_arc:arc_lookup[key]=tuple(float(value) for value in result['arc_px'][ordinal])
            reports.append(dict(group_id=group["id"], actual_brush=actual, channel=channel,
                                instances=len(ids), canonical_sources=result["evidence"]["canonical_source_count"],
                                support_side1_count=int(np.count_nonzero(selected_sides)),
                                counts=result["policy_plan"]["evidence"]["counts"],
                                evidence=result["evidence"], qualification=result["qualification"],
                                boundary_gap_setting_not_applied=True))
            if radius > 0:
                reports[-1].update(intersection_max_gap_px=control["intersection_max_gap_px"],
                    applied_max_gap_px=radius, gap_linker=result["gap_linker"]["evidence"],
                    gap_qualification=result["gap_linker"]["qualification"])
    checkpoint()
    result = dict(lookup=lookup, enabled_actuals=enabled, requested_actuals=requested,
                reports=reports, status=dict(state="ready", max_gap_px=0.0,
                    native_equivalent=False, source_instances_retained=True,
                    boundary_gap_setting_not_applied=True))
    if any(radius > 0 for radius in gap_by_actual.values()):
        result["status"].update(max_gap_px=max(gap_by_actual.values()),
            max_gap_px_by_actual=gap_by_actual,
            profile="caller_declared_intersection_unique_degree1_gap.v1",
            policy_link_length_px=0, gap_geometry_generated=False,
            applied_gap_link_count=sum(row.get("gap_linker", {}).get("applied_link_count", 0) for row in reports))
    if include_arc:result['arc_lookup']=arc_lookup
    return result

# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep the public RENDER phase and style inputs owned by one frame."""

from contextlib import closing


FLAG = 'TOON_AUDIT_PUBLIC_FRAME_OWNER'


def consume_steps(steps, notify):
    with closing(steps):
        while True:
            try:
                detail = next(steps)
            except StopIteration as complete:
                return complete.value
            notify(detail)


def build_phase(geometry, plan, frame, settings, inputs, dashes, dash_controls,
                snapshot_notify, phase_checkpoint, *, phase_inputs=None):
    from . import chain_compute, chain_snapshot

    bindings, controls = inputs
    payload = consume_steps(chain_snapshot.snapshot_steps(
        geometry, plan, frame['view'], frame['mvp'], frame['perspective'],
        frame['width'], frame['height'], 1, settings, bindings, controls,
        share_geometry=True, phase_inputs=phase_inputs), snapshot_notify)
    if dash_controls.needs_metric(dashes):
        payload['include_dash_metric'] = True
    return chain_compute.compute_snapshot(payload, phase_checkpoint)


def build_layers(geometry, plan, frame, settings, inputs, maps, dashes, dash_controls,
                 include_provenance, progress):
    from . import brush_engine, intersection_sources, intersection_strokes, render_object_job, strokes

    def phase(phase_inputs=None):
        return build_phase(geometry, plan, frame, settings, inputs, dashes, dash_controls,
            lambda detail: progress('CHAIN_SNAPSHOT', detail=detail),
            lambda: progress('CHAIN_PHASE'), phase_inputs=phase_inputs)

    _, controls = inputs
    built_phase = None
    if (settings.intersection_enabled
            and any(row['intersection_enabled'] for row in controls['brushes'].values())
            and intersection_strokes._plan(plan) is not None
            and not hasattr(geometry, 'intersection_sources')):
        built_phase = consume_steps(render_object_job.capture_steps(
            geometry, plan, frame, intersection_sources.capture_steps, phase_builder=phase),
            lambda detail: progress('INTERSECTION_CAPTURE', detail=detail))
    if built_phase is None:
        built_phase = phase()

    return consume_steps(strokes.build_layers_steps(
        geometry, plan, frame['view'], frame['mvp'], frame['perspective'],
        frame['width'], frame['height'], 1, settings, include_provenance=include_provenance,
        chain_phase=built_phase, map_amounts=maps, dash_patterns=dashes,
        compact_brush_records=brush_engine.compact_raster_enabled(), compact_source_alpha=True),
        lambda detail: progress('STYLING', detail=detail))

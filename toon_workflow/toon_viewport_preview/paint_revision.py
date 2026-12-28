# SPDX-License-Identifier: GPL-3.0-or-later
"""Author rule compilation belongs to the owning view's plan revision."""

from dataclasses import dataclass

from . import brush_effects, line_functions, line_hierarchy
from .holdout import active as holdout_active
from .paint_preparation import PaintPreparation
from ._native_runtime.author_job.frame_plan.visibility import Visibility


@dataclass(frozen=True, slots=True)
class CompiledPaint:
    effects: dict
    lines: tuple | None
    visibility_rules: dict | None
    batches: tuple | None
    neutral: dict


class RevisionPaint:
    """One resolved plan and scale, with no retained mesh data."""

    def __init__(self, plan, scale):
        self.plan = plan
        self.scale = scale
        self._compiled = None

    def represents(self, plan, scale):
        return self.plan is plan and self.scale == scale

    def inputs(self, checkpoint):
        checkpoint()
        if self._compiled is not None:
            return self._compiled, True
        plan = self.plan
        effects = brush_effects.records(plan['raw'])
        rules = line_functions.records(plan['raw'])
        batches = line_hierarchy.batches(plan)
        lines = None if batches is None else []
        for line, ids in batches or ():
            checkpoint()
            sliced = line_hierarchy.slice_plan(plan, ids, scale=self.scale)
            # Resolve author-only intersection bindings after filtering the
            # group lifecycle and applying Line scale. No view or pose data.
            # Later working copies inherit this immutable recipe.
            from .intersection_strokes import _plan as intersection_plan
            intersection_plan(sliced)
            lines.append((line, sliced))
        # Preserve the original, unsliced line batches for the phase
        # worker. No visibility decisions or author poses are cached here.
        original = None if batches is None else tuple((line,tuple(ids)) for line,ids in batches)
        neutral = {name:(row,brush_effects.neutral(row)) for name,row in effects.items()}
        compiled = CompiledPaint(effects, None if lines is None else tuple(lines), rules, original, neutral)
        checkpoint()
        self._compiled = compiled
        return compiled, False

    def ready_for(self, plan, scale):
        # Borrow only a fully published revision, never wait for preparation.
        return self._compiled if self.represents(plan, scale) else None

    def prepare(self, geometry, settings, checkpoint, metrics):
        compiled, reused = self.inputs(checkpoint)
        enabled = {group.name for group in settings.groups if group.enabled}
        cache = {} if compiled.lines is not None and len(compiled.lines) > 1 else None
        holdout = holdout_active(geometry)
        metrics.update(frame_plan_visibility_palette_reuses=0, frame_plan_visibility_fallbacks=0,
                       frame_plan_occluder_passes=0, frame_plan_visibility_checks=0)
        resolver = Visibility(geometry, line_functions, line_functions.visibility_effective, metrics)

        def visibility(line_plan):
            checkpoint()
            effective = resolver.resolve(line_plan, enabled, checkpoint, cache, records=compiled.visibility_rules)
            return effective or holdout

        if compiled.lines is None:
            return PaintPreparation(compiled.effects, None, visibility(self.plan)), reused
        lines = tuple((line, plan, visibility(plan)) for line, plan in compiled.lines)
        return PaintPreparation(compiled.effects, lines, None), reused

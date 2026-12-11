# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare brush and Line inputs that only read the detached frame."""

from dataclasses import dataclass

from . import brush_effects, line_functions, line_hierarchy
from .holdout import active as holdout_active


@dataclass(frozen=True, slots=True)
class PaintPreparation:
    effects: dict
    lines: tuple | None
    visibility: bool | None


def prepare(geometry, plan, scale, settings, checkpoint):
    effects = brush_effects.records(plan['raw'])
    batches = line_hierarchy.batches(plan)
    enabled = {group.name for group in settings.groups if group.enabled}
    cache = {} if batches is not None and len(batches) > 1 else None
    holdout = holdout_active(geometry)

    def visibility(line_plan):
        checkpoint()
        return line_functions.visibility_effective(geometry, line_plan, enabled,
                                                   checkpoint=checkpoint, _material_cache=cache) or holdout

    if batches is None:
        return PaintPreparation(effects, None, visibility(plan))
    lines = []
    for line, ids in batches:
        checkpoint()
        line_plan = line_hierarchy.slice_plan(plan, ids, scale=scale)
        lines.append((line, line_plan, visibility(line_plan)))
    return PaintPreparation(effects, tuple(lines), None)

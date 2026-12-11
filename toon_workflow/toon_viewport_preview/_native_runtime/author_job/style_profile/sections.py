# SPDX-License-Identifier: GPL-3.0-or-later
"""Opt-in, exclusive wall-clock sections for one detached style request."""

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from time import perf_counter_ns
from unittest.mock import patch


_current = ContextVar('toon_style_sections', default=None)


class Sections:
    def __init__(self):
        self.stack = []
        self.times = {}
        self.started = perf_counter_ns()

    def call(self, name, operation, *args, **kwargs):
        if name is None:
            return operation(*args, **kwargs)
        child = [0]
        self.stack.append(child)
        start = perf_counter_ns()
        try:
            return operation(*args, **kwargs)
        finally:
            elapsed = perf_counter_ns() - start
            self.stack.pop()
            if self.stack:
                self.stack[-1][0] += elapsed
            row = self.times.setdefault(name, [0, 0, 0])
            row[0] += 1
            row[1] += max(0, elapsed-child[0])
            row[2] += elapsed

    def report(self):
        total = perf_counter_ns() - self.started
        exclusive = sum(row[1] for row in self.times.values())
        return dict(total_ms=total/1.e6, unassigned_ms=max(0, total-exclusive)/1.e6,
                    sections={name: dict(calls_or_resumes=count, exclusive_ms=own/1.e6, inclusive_ms=full/1.e6)
                              for name, (count, own, full) in self.times.items()})


@contextmanager
def measure(out):
    """Call from the worker around only the selected compute_style invocation."""
    collector = Sections()
    token = _current.set(collector)
    try:
        yield
    finally:
        _current.reset(token)
        out.update(collector.report())


class TimedIterator(Generator):
    """Measure only execution between yields and preserve generator cleanup."""

    def __init__(self, iterator, collector, name):
        self.iterator, self.collector, self.name = iterator, collector, name

    def send(self, value):
        return self.collector.call(self.name, self.iterator.send, value)

    def throw(self, *args):
        return self.collector.call(self.name, self.iterator.throw, *args)

    def close(self):
        return self.collector.call(self.name, self.iterator.close)


def wrap(operation, name, *, generator=False):
    @wraps(operation)
    def observed(*args, **kwargs):
        collector = _current.get()
        if collector is None:
            return operation(*args, **kwargs)
        result = collector.call(name, operation, *args, **kwargs)
        return TimedIterator(result, collector, name) if generator else result
    return observed


FUNCTIONS = {
    'line_hierarchy': {'slice_plan': 'line_plan_slice'},
    'brush_effects': {'records': 'brush_plan_records'},
    'source_routes': {'select_plan': 'source_select'},
    'strokes': {'_degree_two_chain_count': 'diagnostic_chain_count', 'chain_parameters': 'source_phase_fallback',
                'map_endpoints': 'width_alpha_maps', '_styled_segments': 'python_styled_segments',
                '_merge': 'layer_merge', '_phase_io_gather': 'source_phase_gather'},
    'object_fragments': {'cut': 'object_cut'},
    'line_functions': {'records': 'line_function_plan_records', 'visibility_effective': 'line_function_visibility',
                       'apply': 'line_function_apply', '_triangle_index': 'line_function_triangle_index',
                       '_policy_table': 'line_function_policy_table', '_policy_representatives': 'line_function_representatives'},
    'brush_engine': {'apply_layers': 'brush_authoring', '_reduction_phases': 'brush_source_alpha_phase'},
}
GENERATORS = {
    'object_view': {'prepare_steps': 'object_prepare_in_style'},
    'strokes': {'build_layers_steps': 'build_layer_sections', '_routed_mesh_steps': 'routed_mesh',
                '_styled_segments_steps': 'styled_segments'},
    'intersection_strokes': {'add_layers_steps': 'intersection_layers', '_channel_layers_steps': 'intersection_channel'},
}


def install(pencil, stack):
    """Install after production hooks so the observer follows the actual caller."""
    for generator, modules in ((False, FUNCTIONS), (True, GENERATORS)):
        for module_name, functions in modules.items():
            module = pencil(module_name)
            for name, label in functions.items():
                operation = getattr(module, name, None)
                if operation is None:
                    continue
                observed = wrap(operation, label, generator=generator)
                stack.enter_context(patch.object(module, name, observed))
                if module_name == 'strokes' and name == 'build_layers_steps':
                    # The detached job uses an earlier, by-value import.
                    stack.enter_context(patch.object(pencil('style_job'), name, observed))

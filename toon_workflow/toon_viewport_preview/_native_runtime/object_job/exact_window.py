# SPDX-License-Identifier: GPL-3.0-or-later
"""Recover representable short lines when two approximate projective endpoints coincide."""
from fractions import Fraction
from inspect import getsource
from unittest.mock import patch


def install(pencil, stack, metrics):
    adapter = pencil('object_adapter')
    # The frozen wrapper moved the merge declaration to its prepare step but
    # still reads that local when building the explicit-domain report.
    source = getsource(adapter.classify)
    anchor = '    if merge_domains is not None or merge_outline:\n        report'
    if source.count(anchor) != 1:
        raise RuntimeError('Pinned explicit Object domain report changed')
    defined = source.replace(anchor, '    if merge_domains is not None or merge_outline:\n'
                             '        declared, _ = _merge_declaration(merge_domains)\n        report')
    bindings = {}
    exec(compile(defined, '<prototype explicit Object domains>', 'exec'), vars(adapter), bindings)
    stack.enter_context(patch.object(adapter, 'classify', bindings['classify']))
    original = adapter._perspective_source_span
    metrics['source_window_exact_collapses'] = 0
    metrics['source_window_recovered_spans'] = 0

    def preserve_span(a, b, u0, u1, w0, w1):
        lo, hi = original(a, b, u0, u1, w0, w1)
        if a < b and lo == hi and u0 < u1:
            start, stop, left, right = map(Fraction.from_float, map(float, (u0, u1, w0, w1)))

            def exact(t):
                s = Fraction.from_float(float(t))
                return float(start + (stop - start) * s * left / (s * left + (1 - s) * right))

            lo, hi = exact(a), exact(b)
            metrics['source_window_exact_collapses'] += 1
            metrics['source_window_recovered_spans'] += int(lo < hi)
        return lo, hi

    stack.enter_context(patch.object(adapter, '_perspective_source_span', preserve_span))

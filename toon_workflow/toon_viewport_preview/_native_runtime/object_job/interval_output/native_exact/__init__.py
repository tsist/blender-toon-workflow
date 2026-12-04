# SPDX-License-Identifier: GPL-3.0-or-later
"""Opt-in native exact predicates run in the bounded whole-frame workers."""

import ctypes as ct


class Stats(ct.Structure):
    _fields_ = [(name, ct.c_int64) for name in (
        'attempted', 'solved', 'rejected', 'exact_coefficients', 'zero_area',
        'uncertified_clip', 'tied_depth', 'arithmetic_fallback',
    )]

    @classmethod
    def reset_metrics(cls, metrics):
        for name, _ in cls._fields_:
            metrics[f'interval_output_exact_pairs_{name}'] = 0

    def accumulate(self, metrics):
        for name, _ in self._fields_:
            metrics[f'interval_output_exact_pairs_{name}'] += getattr(self, name)


def bind(dll, base_signature):
    call = dll.toon_object_frame_coverage_exact
    call.restype = ct.c_void_p
    call.argtypes = [*base_signature, ct.POINTER(Stats)]

    def submit(submission, cancel, output, metrics):
        stats = Stats()

        def run(*args):
            return call(*args, ct.byref(stats))

        handle = submission.call(run, cancel, output)
        if handle:
            stats.accumulate(metrics)
        return handle

    return submit

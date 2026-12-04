# SPDX-License-Identifier: GPL-3.0-or-later
"""Submit all eligible independent Line boundary domains in one native job."""

from contextvars import ContextVar
import ctypes as ct
from dataclasses import dataclass
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ...viewport.cancel_request.ticket import native_cancel_address


_request = ContextVar('toon_boundary_author_frame', default=None)
ORIENTATION = {'retained': 0, 'clockwise': 1, 'counterclockwise': 2}
MAX_DOMAINS, MAX_ROWS = 4096, 1_000_000
D, I, P = ct.c_double, ct.c_int, ct.c_void_p


class PhaseDomain(ct.Structure):
    _fields_ = [(name, P) for name in ('ends', 'ranks', 'rows', 'xy', 'phase', 'arc', 'active', 'stats')]
    _fields_ += [(name, D) for name in ('angle', 'ux', 'uy', 'minimum')]
    _fields_ += [(name, I) for name in ('count', 'vertices', 'capacity', 'canonical', 'has_direction', 'orientation', 'status')]


@dataclass(slots=True)
class Job:
    domain: object
    normalized: dict
    descriptor: PhaseDomain
    columns: tuple
    output: tuple
    report: dict
    walk: tuple


def current_request():
    return _request.get()


def address(array):
    return array.ctypes.data if array is not None else None


class FrameBoundary:
    def __init__(self, export, typed, policy, errors, checkpoint, cancel_address, metrics):
        self.export, self.typed, self.policy, self.errors = export, typed, policy, errors
        self.checkpoint, self.cancel_address, self.metrics = checkpoint, cancel_address, metrics
        self.jobs, self.to_seal, self.rows = [], [], 0

    def submit(self, domain, output, report, walk):
        count = len(domain.rows)
        if not count or len(self.jobs) >= MAX_DOMAINS or count > MAX_ROWS-self.rows or len(output[0]) > MAX_ROWS:
            return False
        normalized = self.policy.checked_policy(domain.policy)
        if normalized['seam_tokens']:
            return False
        angle = normalized['split_angle_degrees']
        direction = normalized['line_direction_degrees']
        ux, uy = self.policy._direction_unit(direction)[1] if direction is not None else (0., 0.)
        stats = np.empty(10, dtype=np.int32)
        columns = (np.require(domain.endpoint_codes, np.int32, ('C', 'A')),
                   np.require(domain.source_rank, np.int32, ('C', 'A')),
                   np.require(domain.rows, np.int32, ('C', 'A')),
                   np.require(domain.xy, np.float64, ('C', 'A')))
        phase, active, arc = output
        descriptor = PhaseDomain(*(address(column) for column in (*columns, phase, arc, active, stats)),
                                 -1. if angle is None else angle, ux, uy, normalized['min_length_px'],
                                 count, len(domain.vertex_names), len(phase), 0, int(direction is not None),
                                 ORIENTATION[normalized['closed_orientation']], 0)
        self.jobs.append(Job(domain, normalized, descriptor, (*columns, stats), output, report, walk))
        self.rows += count
        return True

    def seal(self, output):
        self.to_seal.extend(column for column in output if column is not None)

    def flush(self):
        self.checkpoint()
        if self.jobs:
            descriptors = (PhaseDomain * len(self.jobs))(*(job.descriptor for job in self.jobs))
            start = perf_counter()
            status = self.export(descriptors, len(descriptors), native_cancel_address(self.cancel_address))
            seconds = perf_counter() - start
            self.metrics['phase_kernel_s'] += seconds
            self.metrics['phase_frame_batch_seconds'] += seconds
            if status == -1:
                raise self.errors[0]('Native boundary frame cancelled')
            if status:
                raise RuntimeError(f'Native boundary frame incomplete ({status})')
            self.metrics['phase_frame_batch_calls'] += 1
            self.metrics['phase_frame_batch_domains'] += len(self.jobs)
            self.metrics['phase_frame_batch_sources'] += self.rows
            for job, descriptor in zip(self.jobs, descriptors, strict=True):
                self.checkpoint()
                self.finish(job, descriptor.status)
        for column in self.to_seal:
            column.flags.writeable = False
        self.jobs.clear()
        self.to_seal.clear()
        self.rows = 0

    def finish(self, job, status):
        domain, (phase, enabled, arc) = job.domain, job.output
        stats = job.columns[-1]
        if status == -1:
            raise self.errors[0]('Native boundary domain cancelled')
        if status == 2:
            self.metrics['fallback_domains'] += 1
            reason = {1: 'fallback_angle', 2: 'fallback_numeric'}.get(int(stats[0]), 'fallback_other')
            self.metrics[reason] += 1
            self.metrics['phase_frame_exact_domain_fallbacks'] += 1
            linked = self.typed._phase_local_fallback(*job.walk, domain, self.checkpoint)
            spans, active, distances, report = self.typed._linked_boundary_policy(
                linked, range(len(domain.rows)), domain.policy, include_arc=arc is not None,
                seam_anchor=None, checkpoint=self.checkpoint)
            phase[domain.rows], enabled[domain.rows] = spans, active
            if arc is not None:
                arc[domain.rows] = distances
            job.report.update(report)
            return
        if status:
            raise RuntimeError(f'Native boundary domain incomplete ({status})')
        chains, outputs, on, splits, flips, hidden, collapsed, tips, branches, flat = map(int, stats)
        if arc is not None and collapsed:
            raise self.errors[1]('positive source length cannot advance finite prefix')
        size = len(domain.rows)
        result = self.typed._result(range(chains), None, {}, size, domain.chord_sum, chains, 0., tips, branches, flat)
        details = dict(input_sources=size, input_chains=chains, output_chains=outputs, active_chains=on,
                       suppressed_chains=outputs-on, split_output_chains=splits, reversed_chains=flips,
                       seam_token_rotations=0, source_spans=size, suppressed_sources=hidden)
        job.report.update(linker=result['evidence'], counts=details, policy=job.normalized)
        self.metrics['domains'] += 1
        self.metrics['sources'] += size


def flush_current():
    active = current_request()
    if active is not None:
        active.flush()


def install(pencil, dll, stack, metrics, cancel_address):
    """Install after phase-IO rewriting and before the author route cache."""
    compute = pencil('chain_compute')
    typed = pencil('array_phase')
    policy = pencil('_support.chain_policy')
    errors = pencil('phase_jobs').PhaseCancelled, pencil('dash_splitter').DashPrecisionError
    original = compute.compute_snapshot
    abi = dll.core_domain_phase_batch_abi
    abi.argtypes, abi.restype = [], ct.c_uint
    if abi() != 1:
        raise RuntimeError('Unknown native boundary frame ABI')
    export = dll.core_domain_phase_batch
    export.argtypes, export.restype = [ct.POINTER(PhaseDomain), I, P], I
    metrics.update(phase_frame_batch_calls=0, phase_frame_batch_domains=0, phase_frame_batch_sources=0,
                   phase_frame_batch_seconds=0., phase_frame_exact_domain_fallbacks=0)

    def run(payload, checkpoint, *, _pose=None):
        if current_request() is not None:
            return original(payload, checkpoint, _pose=_pose)
        active = FrameBoundary(export, typed, policy, errors, checkpoint, cancel_address, metrics)
        token = _request.set(active)
        try:
            result = original(payload, checkpoint, _pose=_pose)
            active.flush()
            return result
        finally:
            _request.reset(token)

    stack.enter_context(patch.object(compute, 'compute_snapshot', run))

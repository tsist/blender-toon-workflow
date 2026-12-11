# SPDX-License-Identifier: GPL-3.0-or-later
"""Consume current-frame contact columns while retaining exact support fallbacks."""

from os import environ

import numpy as np

from .contact_binding import ContactFrame
from .contact_gather_binding import ContactGatherer, GatherError, PAINT, PHASE


FLAG = 'TOON_OUTLINE_RESIDENT_CONTACT_COLUMNS'


class ResidentContactColumns:
    def __init__(self, dll, original_weights, metrics, cancel_error):
        self.dll = dll
        self.gatherer = ContactGatherer(dll)
        self.original_weights = original_weights
        self.metrics = metrics
        self.cancel_error = cancel_error
        self.weights_supported = None
        metrics.update(resident_contact_phase_rows=0, resident_contact_paint_rows=0,
                       resident_contact_paint_fallback_rows=0)

    @staticmethod
    def enabled():
        return environ.get(FLAG) == '1'

    def read(self, frame, indices, token, *, phase=False, sides=None):
        try:
            return self.gatherer.gather(frame.handle, indices, phase=phase, sides=sides, token=token)
        except GatherError as error:
            if error.status == -7:
                raise self.cancel_error('Cancelled resident contact columns') from None
            return None
        except (ValueError, MemoryError):
            return None

    def phase(self, frame, indices, token):
        columns = self.read(frame, indices, token, phase=True)
        if columns is None or not np.all(columns.valid & PHASE):
            return None
        self.metrics['resident_contact_phase_rows'] += len(indices)
        return columns.xy, columns.w

    def _qualify_weights(self, token):
        # Exercise both NumPy's short and vectorized contraction paths on the
        # requesting worker. Matrix projection has its own admission probe.
        rng = np.random.default_rng(4128)
        n = 273
        triangles = rng.uniform(-2., 2., (n, 3, 3))
        world = rng.uniform(-2.5, 2.5, (n, 2, 3))
        pairs = np.column_stack((np.arange(n, dtype=np.int64), np.arange(n, dtype=np.int64)[::-1]))
        try:
            frame = ContactFrame(self.dll, dict(world=world, triangles=triangles, pair=pairs),
                                 np.eye(4), 1920, 1080, token)
        except ValueError as error:
            if getattr(error, 'status', None) == -7:
                raise self.cancel_error('Cancelled contact weight qualification') from None
            return False
        for size in (1, 17, n):
            indices = np.arange(size, dtype=np.int64)
            sides = (indices % 2).astype(np.int8)
            columns = self.read(frame, indices, token, sides=sides)
            if columns is None or not np.all(columns.valid & PAINT):
                return False
            weights, violation = self.original_weights(world[indices], triangles[pairs[indices, sides]])
            if not np.array_equal(columns.weights, weights) or float(columns.overshoot.max()) != violation:
                return False
        return True

    def weights(self, frame, source, indices, sides, world, token):
        if frame is not None and self.enabled():
            if self.weights_supported is None:
                self.weights_supported = self._qualify_weights(token)
            if self.weights_supported:
                columns = self.read(frame, indices, token, sides=np.ascontiguousarray(sides, dtype=np.int8))
                if columns is not None:
                    return self._merge(source, indices, sides, world, columns)
        return self.original_weights(world, source['triangles'][source['pair'][indices, sides]])

    def _merge(self, source, indices, sides, world, columns):
        valid = (columns.valid & PAINT) != 0
        rejected = ~valid
        count = int(np.count_nonzero(valid))
        violation = float(columns.overshoot[valid].max()) if count else 0.
        self.metrics['resident_contact_paint_rows'] += count
        self.metrics['resident_contact_paint_fallback_rows'] += len(indices) - count
        if count != len(indices):
            triangles = source['triangles'][source['pair'][indices[rejected], sides[rejected]]]
            exact, excess = self.original_weights(world[rejected], triangles)
            columns.weights[rejected] = exact
            violation = max(violation, excess)
        return columns.weights, violation

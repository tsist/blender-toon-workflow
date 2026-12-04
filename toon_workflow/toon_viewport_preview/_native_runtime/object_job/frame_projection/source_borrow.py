# SPDX-License-Identifier: GPL-3.0-or-later
"""Lend the native orthographic source rows to the coverage consumer."""

import numpy as np

from .borrow import Destructor, Lease, orthographic_columns


class SourceFrameBorrow:
    def __init__(self, dll, columns_type):
        self._columns_type = columns_type
        self._destroy = Destructor(dll, 'toon_object_source_columns_close')

    def take(self, handle):
        """Transfer a successful submission's sole release obligation to a lease."""
        return Lease(handle, self._destroy)

    def block(self, lease, view):
        """Build read-only metadata and projection arrays from a successful view."""
        count = view.rows
        values = (
            lease.array(view.pairs, np.int64, (count, 2)),
            lease.array(view.originals, np.int64, (count,)),
            lease.array(view.silhouette, np.bool_, (count,)),
            lease.array(view.both, np.bool_, (count,)),
            lease.array(view.support, np.int64, (count, 6)),
        )
        # The orthographic export validates finiteness before publishing a frame.
        return values, orthographic_columns(self._columns_type, lease, view)

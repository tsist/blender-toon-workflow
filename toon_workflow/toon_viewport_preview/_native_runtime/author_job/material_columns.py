# SPDX-License-Identifier: GPL-3.0-or-later
"""Resolve Line function material visibility from a job-local palette and face IDs."""

from dataclasses import dataclass
from inspect import getsource
from textwrap import dedent
from time import perf_counter
from unittest.mock import patch

import numpy as np


CAPACITY_BYTES = 32 * 1024 ** 2
CACHE_BYTES_KEY = ('author-job', 'material-columns-bytes')
STRING_TYPES = (str, np.str_)


@dataclass(frozen=True, slots=True)
class MaterialColumn:
    names: np.ndarray
    codes: np.ndarray | None

    @property
    def retained_bytes(self):
        return self.names.nbytes + (0 if self.codes is None else self.codes.nbytes)

    def selected_names(self, faces):
        if faces is None:
            return self.names
        if self.codes is None:
            return self.names if np.any(faces) else ()
        used = np.zeros(len(self.names), dtype=np.bool_)
        used[self.codes[faces]] = True
        return self.names[used]


def material_codes(values):
    if type(values) is not np.ndarray or values.ndim != 1 or values.dtype.kind not in 'UO':
        return None
    if not len(values):
        return MaterialColumn(values.copy(), None)
    if values.strides[0] == 0:
        return MaterialColumn(values[:1].copy(), None) if type(values[0]) in STRING_TYPES else None
    if values.dtype.kind == 'O' and not all(type(value) in STRING_TYPES for value in values):
        return None

    # Captured polygon order has long runs of the same material. Encode their
    # names once and retain a compact integer column for partial selections.
    starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    if len(starts) == 1:
        return MaterialColumn(values[:1].copy(), None)
    if 4 * len(starts) < len(values):
        names, runs = np.unique(values[starts], return_inverse=True)
        codes = np.repeat(runs.astype(np.int32), np.diff(np.r_[starts, len(values)]))
    else:
        names, inverse = np.unique(values, return_inverse=True)
        codes = inverse.astype(np.int32)
    return MaterialColumn(names, codes)


def install(pencil, stack, metrics):
    functions = pencil('line_functions')
    fallback = functions.distinct_names
    metrics.update(material_column_builds=0, material_column_hits=0, material_faces_encoded=0,
                   material_column_bytes_peak=0, material_column_s=0., material_column_fallbacks=0)

    def names_for_visibility(values, cache, faces=None):
        # Only an owning author build supplies this cache. Other callers retain
        # the original checks, including custom arrays and object identities.
        if cache is None:
            return fallback(values, cache) if faces is None else values[faces]
        cache_key = ('author-job-material-column', id(values))
        row = cache.get(cache_key)
        if row is not None and row[0] is values:
            column = row[1]
            metrics['material_column_hits'] += 1
        else:
            started = perf_counter()
            column = None
            budget = CAPACITY_BYTES - cache.get(CACHE_BYTES_KEY, 0)
            if budget > 0 and type(values) is np.ndarray and values.ndim == 1 and len(values) * 4 <= CAPACITY_BYTES:
                column = material_codes(values)
            if column is not None and column.retained_bytes <= budget:
                used = CAPACITY_BYTES - budget + column.retained_bytes
                cache[CACHE_BYTES_KEY] = used
                metrics['material_column_bytes_peak'] = max(metrics['material_column_bytes_peak'], used)
                metrics['material_column_builds'] += 1
                metrics['material_faces_encoded'] += len(values)
            else:
                column = None
            cache[cache_key] = (values, column)
            metrics['material_column_s'] += perf_counter() - started
        if column is None:
            metrics['material_column_fallbacks'] += 1
            return fallback(values, cache) if faces is None else values[faces]
        return column.selected_names(faces)

    original = functions.visibility_effective
    code = dedent(getsource(original))
    changes = (
        ('occluder_materials.update(distinct_names(materials,_material_cache))',
         'occluder_materials.update(_author_job_material_names(materials,_material_cache))'),
        ('source_materials.update(distinct_names(materials,_material_cache) if whole else materials[faces])',
         'source_materials.update(_author_job_material_names(materials,_material_cache,None if whole else faces))'),
    )
    for before, after in changes:
        if code.count(before) != 1:
            raise RuntimeError('Frozen material visibility source changed')
        code = code.replace(before, after)
    stack.enter_context(patch.object(functions, '_author_job_material_names', names_for_visibility, create=True))
    namespace = {}
    exec(compile(code, '<author job material visibility>', 'exec'), vars(functions), namespace)
    stack.enter_context(patch.object(functions, 'visibility_effective', namespace['visibility_effective']))

# SPDX-License-Identifier: GPL-3.0-or-later
"""Complete source Alpha columns for a privately owned author frame."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class _Curve:
    original: object
    values: np.ndarray
    packed: np.ndarray
    packed_key: bytes
    constant: float
    positions: np.ndarray


class Curves:
    """Bind accepted same-revision curves before the frame enters packing."""

    def __init__(self):
        self._codes = {}
        self.rows = []

    def code(self, curve, plain_scalars):
        key = id(curve)
        if key in self._codes:
            return self._codes[key]
        if curve is None:
            values = np.ones(1)
        else:
            if type(curve) not in (np.ndarray, list, tuple):
                return None
            if type(curve) in (list, tuple) and (
                not 1 <= len(curve) <= 1024 or any(type(value) not in plain_scalars for value in curve)
            ):
                return None
            try:
                values = np.asarray(curve)
            except (ValueError, OverflowError, TypeError):
                return None
            if (values.ndim != 1 or not 1 <= len(values) <= 1024
                    or values.dtype.kind not in 'iuf' or values.dtype.itemsize > 8
                    or not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1)):
                return None
        values = values.copy()
        packed = values.astype(np.float32)
        constant = float(values[0]) if np.all(values == values[0]) else np.nan
        ordinal = len(self.rows)
        self.rows.append(_Curve(curve, values, packed, packed.tobytes(), constant,
                                np.linspace(0., 1., len(values))))
        self._codes[key] = ordinal
        return ordinal


@dataclass(frozen=True, slots=True)
class References:
    curves: Curves
    xy: np.ndarray
    maps: np.ndarray
    weights: np.ndarray
    phases: np.ndarray
    scales: np.ndarray
    codes: np.ndarray

    def __len__(self):
        return len(self.xy)

    def __getitem__(self, index):
        code = self.codes[index]
        function = dict(map=self.maps[index], weights=self.weights[index], phase=self.phases[index],
                        curve=self.curves.rows[code].original, scale=float(self.scales[index]))
        return dict(xy=self.xy[index], function=function)

    @classmethod
    def concatenate(cls, columns):
        if len(columns) == 1:
            return columns[0]
        # The same frame registry owns every code in these columns.
        return cls(columns[0].curves, *(np.concatenate([getattr(block, field) for block in columns])
                    for field in ('xy', 'maps', 'weights', 'phases', 'scales', 'codes')))


def from_projection(registry, code, indices, valid, xy, weights, parameters, alpha_map, alpha_scale):
    """Store only references that the original materializer would emit."""
    selected = indices[valid]
    references = References(registry, xy[valid], alpha_map[selected], weights[valid], parameters[selected],
                            np.full(len(selected), alpha_scale, np.float64),
                            np.full(len(selected), code, np.int32))
    local_ids = np.full(len(parameters), -1, np.int64)
    local_ids[selected] = np.arange(len(selected))
    return references, local_ids


def write_block(refs, first, end, descriptors, tables, knots, offset, limit, maximum_fn):
    """Fill one bounded block and append knots in first-used source order."""
    block = slice(first, end)
    xy, maps, weights = refs.xy[block], refs.maps[block], refs.weights[block]
    phase, scale, codes = refs.phases[block], refs.scales[block], refs.codes[block]
    curves = refs.curves.rows
    constant = np.asarray([curve.constant for curve in curves], np.float64)[codes]
    same_phase = phase[:, 0] == phase[:, 1]
    for code in (np.unique(codes[same_phase]) if same_phase.any() else ()):
        selected = same_phase & (codes == code)
        curve = curves[code]
        constant[selected] = np.interp(phase[selected, 0], curve.positions, curve.values)
    uniform = np.full(end - first, -1., np.float64)
    zeros = (scale == 0) | ((maps[:, 0] == 0) & (maps[:, 1] == 0))
    same = (maps[:, 0] == maps[:, 1]) & ~np.isnan(constant) & ~zeros
    uniform[zeros] = 0.
    uniform[same] = maps[same, 0] * constant[same] * scale[same]
    gpu_xy = xy.astype(np.float32).astype(np.float64)
    tiny = np.finfo(np.float32).tiny
    point = ((abs(gpu_xy[:, 1, 0] - gpu_xy[:, 0, 0]) <= tiny) &
             (abs(gpu_xy[:, 1, 1] - gpu_xy[:, 0, 1]) <= tiny))
    maximum = np.where(uniform >= 0, uniform, 1.)
    for local in np.flatnonzero(point & (uniform < 0)):
        maximum[local] = maximum_fn(refs[first + local]['function'])

    output = descriptors[4 * first:4 * end].reshape(-1, 4, 4)
    output[:, 0] = xy.reshape(-1, 4)
    output[:, 1, 2], output[:, 1, 3] = maximum, uniform
    output[:, 2, :2], output[:, 2, 2:] = maps, weights
    output[:, 3, :2], output[:, 3, 2], output[:, 3, 3] = phase, scale, 1.

    variable = np.flatnonzero(uniform < 0)
    if not len(variable):
        return offset, int(np.count_nonzero(point))
    variable_codes = codes[variable]
    if (variable_codes == variable_codes[0]).all():
        first_rows = variable[:1]
    else:
        _, first_instances = np.unique(variable_codes, return_index=True)
        first_rows = variable[np.sort(first_instances)]
    for local in first_rows:
        code = codes[local]
        curve = curves[code]
        if curve.packed_key not in tables:
            count = len(curve.packed)
            if offset + count >= limit:
                raise ValueError('Source Alpha table exceeds exact float32 indexing')
            knot_block = np.zeros((count, 4), np.float32)
            knot_block[:, 1] = curve.packed
            tables[curve.packed_key] = offset, count
            knots.append(knot_block)
            offset += count
        output[(codes == code) & (uniform < 0), 1, :2] = tables[curve.packed_key]
    return offset, int(np.count_nonzero(point))

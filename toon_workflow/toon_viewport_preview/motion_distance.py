# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded, view-independent brush data for interactive line rendering.

Lengths are in scene units. Compute the *current* camera distance on the GPU,
never freeze a pixel gain into a pose. The full renderer still evaluates the
entire brush and resamples the visible screen-space path every four pixels.
"""
from __future__ import annotations

import numpy as np


class Profiles:
    def __init__(self, plan):
        self.rows = (plan['raw']['request'].get('brush_effects') or {}).get('brushes', {})
        self.tables = {}

    def get(self, actual):
        if actual not in self.rows:
            return None
        if actual not in self.tables:
            from .brush_effects import checked
            self.tables[actual] = camera_curve(checked(self.rows[actual]))
        return self.tables[actual]


def camera_curve(row):
    """Merge size and alpha knots without approximating either function."""
    from .brush_engine import _reduction_only
    if not _reduction_only(row):
        return None
    samples = {}
    for kind, entry in row['reduction']['VISIBLE'].items():
        if not entry['enabled']:
            continue
        if entry['refer_object_on']:
            return None
        lo, hi = entry['reduction_start'], entry['reduction_end']
        knots = np.asarray(entry['curve'], np.float64)
        samples[kind] = (lo + (hi-lo)*knots[:, 0], knots[:, 1])
    if not samples:
        return None
    coords = np.concatenate([x[0] for x in samples.values()])
    if type(coords) is np.ndarray and coords.dtype==np.float64 and coords.ndim==1 and coords.size<=1024:
        # Use the same float64 sort, equal-NaN and duplicate handling.
        coords = np.unique(coords, return_counts=True)[0]
    else:
        coords = np.unique(coords)
    if not 2 <= len(coords) <= 32:
        return None
    table = np.ones((len(coords), 4), np.float32)
    table[:, 0] = coords
    for j, kind in enumerate(('size', 'alpha'), 1):
        if kind in samples:
            table[:, j] = np.interp(coords, *samples[kind])
    table[:, 1] *= row['stroke']['size']
    # An amplifier invalidates the clip guard. A zero at BOTH endpoints
    # can hide an entire long edge whose middle is inside the distance
    # range. Leave those curves to the fully resampled pass. Reject distances
    # which round to a duplicate key, including very large scene offsets.
    if (not np.isfinite(table).all() or np.any(np.diff(table[:, 0]) <= 0.)
            or np.any(table[:, 1:3] <= 0.) or np.any(table[:, 1:3] > 1.)):
        return None
    return table


def taper_plan(pairs, brush):
    """Store topology, never the previous pose's normalized lengths."""
    from .strokes import _ordered_chains
    size, alpha = brush.get('size_curve'), brush.get('alpha_curve')
    if size is None and alpha is None:
        return ()
    if any(v is not None and (min(v) <= 0. or max(v) > 1.) for v in (size, alpha)):
        return ()
    paths = _ordered_chains(pairs)
    layout = np.empty((len(pairs), 4), np.int32)
    i = 0
    for chain in paths:
        j = i + len(chain)
        for k, (edge, forward) in enumerate(chain, i):
            layout[k] = (edge, int(forward), i, j)
        i = j
    def array(v):
        return np.asarray(v if v is not None else (), np.float64)
    return layout, array(size), array(alpha)


def ink_for_pose(group):
    """Resolve endpoint taper on the current uncut 3D path, once per batch."""
    world, _, _, widths, inks = group[:5]
    if len(group) <= 6:
        return widths, inks
    layout, size, alpha = group[6:]
    edges, forward, start, end = layout.T
    delta = world[:, 1] - world[:, 0]
    lengths = np.linalg.norm(delta, axis=1)[edges]
    if not np.isfinite(lengths).all():
        return widths, inks
    # Normalize independently before accumulating. Huge paths must not hide
    # submillimetre movement on unrelated tiny chains in this brush run.
    starts = np.flatnonzero(start == np.arange(len(edges)))
    peaks = np.maximum.reduceat(lengths, starts)
    scale = np.repeat(peaks, end[starts]-starts)
    lengths /= np.where(scale>0., scale, 1.)
    prefix = np.empty(len(edges)+1, np.float64)
    prefix[0] = 0.
    np.cumsum(lengths, out=prefix[1:])
    base = prefix[start]
    total = prefix[end] - base
    span = np.where(total>0., total, 1.)
    phase = np.empty((len(edges),2), np.float64)
    phase[edges, 1-forward] = (prefix[:-1]-base)/span
    phase[edges, forward] = (prefix[1:]-base)/span
    if len(size):
        widths = widths * np.interp(phase, np.linspace(0.,1.,len(size)), size)
    if len(alpha):
        inks = inks.copy()
        inks[:, 3:5] *= np.interp(phase, np.linspace(0.,1.,len(alpha)), alpha)
    return widths, inks


def pack(curves, vertex_ids, count, budget):
    """Append compact metadata after existing RGBA colors, addressed at count.

    A single brush has one descriptor (start, size, fan start, fan size).
    Mixed materials store one float descriptor index per vertex. Unassigned
    vertices have zero width and never gain coverage. Stroke colors and
    ownership are never packed together or quantized.
    """
    if not any(p is not None for pair in curves for p in pair):
        return None
    mixed = len(curves) > 1
    base = 1 + (count+3)//4 if mixed else 0
    data_start = base + len(curves)
    tables = {id(p): p for pair in curves for p in pair if p is not None}
    required = data_start + sum(map(len, tables.values()))
    if required*16 > budget or count+required >= 1<<24:
        return None
    out = np.zeros((required, 4), np.float32)
    if mixed:
        out[0, 0] = -1.
        out[1:base].ravel()[:count] = vertex_ids + (count + base)
    offsets = {id(None): (0, 0)}
    for key, curve in tables.items():
        end = data_start + len(curve)
        out[data_start:end] = curve
        offsets[key] = (count + data_start, len(curve))
        data_start = end
    for k, (main, fan) in enumerate(curves, base):
        out[k] = (*offsets[id(main)], *offsets[id(fan)])
    return out


def lens_values(projection, perspective):
    """Reconstruct view XY from NDC for both shifted and centered cameras."""
    p = projection
    if perspective:
        x, y = p[0][2], p[1][2]
    else:
        x, y = -p[0][3], -p[1][3]
    return (1./p[0][0], 1./p[1][1], x, y)


LOOKUP = """
    vec3 curveKnot(sampler2D src, int n) {
        return texelFetch(src, ivec2(n&2047, n>>11), 0).xyz;
    }
    vec2 cameraGain(sampler2D src, ivec2 spec, float d) {
        if(spec.y < 2) return vec2(1.);
        vec3 prev=curveKnot(src, spec.x);
        if(d <= prev.x) return prev.yz;
        for(int i=1; i<spec.y; ++i) {
            vec3 nextKnot=curveKnot(src, spec.x+i);
            if(d <= nextKnot.x) {
                return mix(prev.yz, nextKnot.yz, (d-prev.x)/(nextKnot.x-prev.x));
            }
            prev=nextKnot;
        }
        return prev.yz;
    }
"""


CONTOUR = LOOKUP + """
    vec2 contourGain(int base, int vertex, bool fan, vec2 ndc, float z) {
        ivec4 header=ivec4(fetchRow(paintMap, base));
        if(header.x<0) {
            vec4 ids=fetchRow(paintMap, base+1+(vertex>>2));
            header=ivec4(fetchRow(paintMap, int(ids[vertex&3])));
        }
        vec4 lens=motionCamera.lens;
        vec2 xy=(ndc+lens.zw)*lens.xy;
        if(policy.y>0.5)xy*=abs(z);
        return cameraGain(paintMap, fan ? header.zw : header.xy, length(vec3(xy,z)));
    }
"""

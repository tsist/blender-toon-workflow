# SPDX-License-Identifier: GPL-3.0-or-later
"""Experimental affine screen/depth solid intervals in projected float64 space.

Original implementation. The bounded CSR broad phase and affine half-plane
design were compared with PENumbra; no upstream code or empirical filters are
included. Frozen projected float64 coordinates define the numeric input domain.
The ORTHO adapter supplies view-space depth directly; the PERSP adapter supplies
screen NDC plus a monotone affine function of reciprocal clip-w.
"""
from fractions import Fraction
from contextvars import ContextVar
from contextlib import contextmanager
import json
import math
import time
import numpy as np

from .geometry import _NUMERIC_EPS, _camera_parameters, _require
from .visibility import _screen_interval, _triangle_culling
from .intervals import UnresolvedVisibility, union_intervals, _subtract_unioned, domain_envelope

# No global tolerance. The renderer and analytic API retain strict interval
# contracts, including on other workers while a live viewport is updating.
_live_projection = ContextVar('toon_live_projection', default=False)


@contextmanager
def live_projection():
    token = _live_projection.set(True)
    try:
        yield
    finally:
        _live_projection.reset(token)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _fcross(a, b):
    return a[0] * b[1] - a[1] * b[0]


_ZERO_FRACTION = Fraction(0)


def _dyadic(values):
    """Scale frozen float inputs to integers over one binary denominator."""
    ratios = [float(value).as_integer_ratio() for value in values]
    scale = max(denominator for _, denominator in ratios)
    return tuple(numerator * (scale // denominator) for numerator, denominator in ratios), scale


def _representable_fraction(value):
    if not value:
        return 0.
    try:
        result = float(value)
    except OverflowError as error:
        raise UnresolvedVisibility('Exact geometric coefficient exceeds float64') from error
    if not math.isfinite(result) or result == 0:
        raise UnresolvedVisibility('Nonzero exact geometric coefficient is not representable in float64')
    return result


def _exact_cross_points(a, b, p):
    # These coordinate equalities prove collinearity in the frozen input
    # domain, without evaluating or relaxing an orientation tolerance.
    if ((a[0] == b[0] == p[0]) or (a[1] == b[1] == p[1])
            or (p[0] == a[0] and p[1] == a[1])
            or (p[0] == b[0] and p[1] == b[1])):
        return _ZERO_FRACTION
    (ax, ay, bx, by, px, py), scale = _dyadic(v for point in (a, b, p) for v in point)
    det = (bx-ax)*(py-ay) - (by-ay)*(px-ax)
    return Fraction(det, scale*scale)


def _exact_gap(tri_xy, tri_depth, point, source_depth):
    (ax, ay, bx, by, cx, cy, px, py), _ = _dyadic(v for row in (*tri_xy, point) for v in row)
    ab, ac, ap = (bx-ax, by-ay), (cx-ax, cy-ay), (px-ax, py-ay)
    det = _fcross(ab, ac)
    if not det:
        raise UnresolvedVisibility('Zero projected area has no affine depth plane')
    (za, zb, zc, zs), scale = _dyadic((*tri_depth, source_depth))
    # One XY denominator applies to every determinant, so it cancels from
    # both barycentric weights before combining the depth numerators.
    numerator = (za-zs)*det + _fcross(ap, ac)*(zb-za) + _fcross(ab, ap)*(zc-za)
    return Fraction(numerator, det*scale)


def _exact_clipped_positive(f0, f1, lo, hi):
    """Test whether the exact root leaves a positive part of [lo, hi]."""
    if all(map(math.isfinite, (f0, f1, lo, hi))):
        if hi <= lo:
            return False
        a, a_denominator = abs(float(f0)).as_integer_ratio()
        b, b_denominator = abs(float(f1)).as_integer_ratio()
        bound = hi if f0 < 0 else lo
        numerator, denominator = float(bound).as_integer_ratio()
        a, b = a*b_denominator, b*a_denominator
        sample, cut = a*denominator, numerator*(a+b)
        return sample < cut if f0 < 0 else sample > cut
    # Preserve conversion failure and its original operand order for an input
    # that overflowed before reaching this exceptional clipping branch.
    left_sample, right_sample = Fraction.from_float(float(f0)), Fraction.from_float(float(f1))
    root = left_sample / (left_sample-right_sample)
    left, right = Fraction.from_float(float(lo)), Fraction.from_float(float(hi))
    return max(left,root) < right if f0 < 0 else left < min(right,root)


def _uncertified_root_contacts(f0, divisor, lo, hi, rows):
    """Retain the collapsed rows whose exact crossing can still leave coverage."""
    denominator = np.abs(divisor[rows])
    start, stop = lo[rows], hi[rows]
    with np.errstate(over='ignore', under='ignore', invalid='ignore', divide='ignore'):
        lower_denominator = np.nextafter(denominator, 0.)
        upper_denominator = np.nextafter(denominator, np.inf)
        eligible = (np.isfinite(upper_denominator) & (lower_denominator > 0.)
                    & np.isfinite(start) & np.isfinite(stop))
        sample = np.abs(f0[rows])
        increasing = f0[rows] < 0.
        # A predecessor and successor enclose the exact denominator. Expand
        # the rounded quotient once more in the opposing directions.
        selected_denominator = np.where(increasing, upper_denominator, lower_denominator)
        direction = np.where(increasing, -np.inf, np.inf)
        root = np.nextafter(sample / selected_denominator, direction)
    outside = np.where(increasing, stop <= root, start >= root)
    return rows[~(eligible & ((stop <= start) | outside))]


def _clip_positive(values0, values1, lo, hi, strict=False, unresolved=None):
    """Vectorized affine >=0 clipping; strict removes identically zero functions.

    Only endpoints of a positive measure interval are represented, so the open
    versus closed endpoint distinction does not create a line segment by itself.
    When ``unresolved`` is supplied, exact-positive pieces that collapse in
    float64 are marked there instead of raising, so the caller can replay the
    complete clipping with exact rational endpoints for only those pairs.
    """
    f0, f1 = np.asarray(values0), np.asarray(values1)
    alive = ~((f0 < 0) & (f1 < 0))
    if strict:
        alive &= ~((f0 == 0) & (f1 == 0))
    crossing = (f0 < 0) != (f1 < 0)
    root = np.zeros_like(f0, dtype=np.float64)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        divisor = f0-f1
        np.divide(f0, divisor, out=root, where=crossing)
    # If an affine endpoint is exactly zero, its root is exactly 0 or 1.
    # Rational conversion cannot add information for that identity.
    uncertain_root = crossing & (f0 != 0) & (f1 != 0)
    for j in np.flatnonzero(uncertain_root & (~np.isfinite(divisor) | ~np.isfinite(root) | (root<=0) | (root>=1))):
        exact = Fraction.from_float(float(f0[j])) / (Fraction.from_float(float(f0[j]))-Fraction.from_float(float(f1[j])))
        root[j] = float(exact)
        if 0 < exact < 1 and not 0 < root[j] < 1:
            if unresolved is None:
                raise UnresolvedVisibility('Positive clipping interval cannot be represented in float64')
            # A rounded endpoint on one plane is not proof that the final
            # clipped interval is unrepresentable. Replay all planes exactly.
            # Live strict depth checks replay only a collapsed positive span.
            if not strict or not _live_projection.get():
                unresolved[j] = True
    new_lo = np.where(crossing & (f0 < 0), np.maximum(lo, root), lo)
    new_hi = np.where(crossing & (f1 < 0), np.minimum(hi, root), hi)
    bad_positive = np.zeros(len(f0), dtype=bool)
    collapsed = np.flatnonzero(uncertain_root & alive & (new_hi<=new_lo))
    if (len(collapsed) >= 16 and f0.dtype == f1.dtype == np.float64
            and isinstance(lo, np.ndarray) and isinstance(hi, np.ndarray) and lo.shape == hi.shape == f0.shape):
        collapsed = _uncertified_root_contacts(f0, divisor, lo, hi, collapsed)
    for j in collapsed:
        if _exact_clipped_positive(f0[j], f1[j], lo[j], hi[j]):
            if unresolved is None:
                raise UnresolvedVisibility('Positive clipped piece collapsed in float64')
            bad_positive[j] = True
    if unresolved is not None:
        unresolved |= bad_positive
    lo, hi = new_lo, new_hi
    alive &= hi > lo
    if unresolved is not None:
        # Keep flagged pairs in the caller's live set until the exact replay
        # either restores a representable positive interval or proves it empty.
        alive |= unresolved
    return lo, hi, alive


def _visible_back_intervals(g0, g1, lo, hi, domains, source_domain, visible, stats):
    """Discard a collapsed back hit only when it cannot change a visible line category."""
    unresolved = np.zeros(len(g0), dtype=bool)
    blo, bhi, back = _clip_positive(g0, g1, lo, hi, strict=True, unresolved=unresolved)
    if not np.any(unresolved):
        return blo, bhi, back

    def exact_piece(j, start, end):
        a, b = Fraction.from_float(float(g0[j])), Fraction.from_float(float(g1[j]))
        left = max(start, Fraction.from_float(float(lo[j])))
        right = min(end, Fraction.from_float(float(hi[j])))
        if a <= 0 and b <= 0:
            return None
        if a < 0:
            left = max(left, a / (a-b))
        elif b < 0:
            right = min(right, a / (a-b))
        return (left, right) if left < right else None

    exact_visible = [(Fraction.from_float(float(a)), Fraction.from_float(float(b))) for a, b in visible]
    for hit in np.flatnonzero(unresolved):
        domain = domains[hit]
        for start, end in exact_visible:
            span = exact_piece(hit, start, end)
            if span is None:
                continue
            start, end = span
            if _live_projection.get() and float(start) == float(end):
                continue
            possible = np.flatnonzero(back & (hi >= float(start)) & (lo <= float(end)))
            covering = domain != source_domain
            for other in possible:
                overlap = exact_piece(other, start, end)
                if overlap is None:
                    continue
                if domains[other] != domain:
                    raise UnresolvedVisibility('Collapsed positive back hit intersects a different visible domain')
                if not unresolved[other] and overlap == span:
                    covered_lo = Fraction.from_float(float(blo[other]))
                    covered_hi = Fraction.from_float(float(bhi[other]))
                    covering |= covered_lo <= start and end <= covered_hi
            if not covering:
                raise UnresolvedVisibility('Collapsed positive back hit can change the visible line category')
        stats['irrelevant_collapsed_back_hits'] = stats.get('irrelevant_collapsed_back_hits', 0) + 1
    return blo, bhi, back & ~unresolved


def _exact_positive_clip(interval, f0, f1, *, strict):
    if interval is None or max(f0, f1) < 0 or (strict and max(f0, f1) == 0):
        return None
    lo, hi = interval
    if f0 < 0:
        lo = max(lo, f0 / (f0 - f1))
    elif f1 < 0:
        hi = min(hi, f0 / (f0 - f1))
    return (lo, hi) if lo < hi else None


def _exact_front_interval(index, triangle, edge, interval):
    """Replay triangle, depth-range and front coverage on the frozen input."""
    from .analytic_batches import _exact_clip_interval

    vertices = index.xy[triangle]
    depths = index.depth[triangle]
    span = _exact_clip_interval(vertices, edge['xy'], interval, index.vertices[triangle])
    if span is None:
        return None
    gaps = [_exact_gap(vertices, depths, point, depth) for point, depth in zip(edge['xy'], edge['depth'])]
    target = [gap + Fraction.from_float(float(depth)) for gap, depth in zip(gaps, edge['depth'])]
    near, far = (Fraction.from_float(float(index.cp[key])) for key in ('near', 'far'))
    span = _exact_positive_clip(span, *(depth - near for depth in target), strict=False)
    span = _exact_positive_clip(span, *(far - depth for depth in target), strict=False)
    return _exact_positive_clip(span, *(-gap for gap in gaps), strict=True)


def _certify_front_coverage(index, ids, edge, interval, lo, hi, g0, g1, flo, fhi, front, unresolved, stats, *, checkpoint=None):
    """Replay collapsed pairs and retain only proven front coverage."""
    if not np.any(unresolved):
        return front
    ordinary = front & ~unresolved
    exact = {}

    def replay(j):
        if j not in exact:
            exact[j] = _exact_front_interval(index, int(ids[j]), edge, interval)
        return exact[j]

    for ordinal, hit in enumerate(np.flatnonzero(unresolved)):
        if checkpoint is not None and ordinal % 128 == 0:
            checkpoint()
        span = replay(hit)
        if span is None:
            stats['empty_collapsed_front_hits'] = stats.get('empty_collapsed_front_hits', 0) + 1
            continue
        start, end = span
        pieces = []
        candidates = np.flatnonzero(ordinary & (fhi >= float(start)) & (flo <= float(end)))
        for ordinal, other in enumerate(candidates):
            if checkpoint is not None and ordinal % 128 == 0:
                checkpoint()
            witness = replay(other)
            if witness is None:
                continue
            left = max(start, witness[0], Fraction.from_float(float(flo[other])))
            right = min(end, witness[1], Fraction.from_float(float(fhi[other])))
            if left < right:
                pieces.append((left, right))
        cursor = start
        for ordinal, (left, right) in enumerate(sorted(pieces)):
            if checkpoint is not None and ordinal % 128 == 0:
                checkpoint()
            if left > cursor:
                break
            cursor = max(cursor, right)
            if cursor >= end:
                break
        if cursor < end:
            rounded_start, rounded_end = float(start), float(end)
            if rounded_start < rounded_end:
                # Clipping the approximate gap against rounded triangle bounds
                # lost an interval that the exact replay can still represent.
                flo[hit], fhi[hit] = rounded_start, rounded_end
                ordinary[hit] = True
                stats['recovered_collapsed_front_hits'] = stats.get('recovered_collapsed_front_hits', 0) + 1
                continue
            if _live_projection.get() and rounded_start == rounded_end:
                # The exact replay certifies a contact that has a single
                # representable screen parameter. It cannot cover a span.
                stats['viewport_point_contacts'] = stats.get('viewport_point_contacts', 0) + 1
                continue
            triangle = int(ids[hit])
            error = UnresolvedVisibility('Positive clipped front piece collapsed without certified coverage')
            error.visibility_context = dict(object_id=edge['object_id'], edge_id=edge['edge_id'],
                                            stage='front_coverage_certificate', interval=list(interval))
            note = dict(object_id=str(edge['object_id']), edge_id=str(edge['edge_id']),
                        source_vertices=[int(v) for v in edge['vertex_ids']], effective_triangle=triangle,
                        triangle_object=int(index.source_object_index[triangle]),
                        source_triangle=int(index.source_triangle_index[triangle]),
                        source_xy=np.asarray(edge['xy']).tolist(), source_depth=np.asarray(edge['depth']).tolist(),
                        projected_triangle=index.xy[triangle].tolist(), triangle_depth=index.depth[triangle].tolist(),
                        triangle_vertices=index.vertices[triangle].tolist(),
                        source_interval=list(map(float, interval)), near_far=[float(index.cp[key]) for key in ('near', 'far')],
                        clipped_interval=[float(lo[hit]), float(hi[hit])], gap=[float(g0[hit]), float(g1[hit])],
                        exact_front=[str(start), str(end)], certified_until=str(cursor),
                        ordinary_candidates=len(candidates))
            error.add_note(json.dumps(note, allow_nan=False))
            raise error
        stats['covered_collapsed_front_hits'] = stats.get('covered_collapsed_front_hits', 0) + 1
    return ordinary


def _front_intervals(index, ids, edge, interval, lo, hi, g0, g1, stats, *, checkpoint=None):
    unresolved = np.zeros(len(ids), dtype=bool)
    flo, fhi, front = _clip_positive(-g0, -g1, lo, hi, strict=True, unresolved=unresolved)
    front = _certify_front_coverage(index, ids, edge, interval, lo, hi, g0, g1,
                                    flo, fhi, front, unresolved, stats, checkpoint=checkpoint)
    return flo, fhi, front


def _grid_index(selected, x0, x1, y0, y1, nx, ny, counts, total, checkpoint):
    """Sort (cell, triangle) references once, reusing the key buffer for final IDs."""
    cell_count = nx * ny
    if not total:
        return np.zeros(cell_count + 1, dtype=np.int64), np.empty(0, dtype=np.int64)
    triangle_bits = int(selected[-1]).bit_length()
    # The separator for the last cell must fit as well. For larger inputs
    # keep full-width records, preserving the same lexicographic order.
    packed = triangle_bits + cell_count.bit_length() <= 64
    dtype = np.uint64 if packed else [('cell', np.int64), ('triangle', np.int64)]
    keys = np.empty(total, dtype=dtype)
    widths = x1 - x0 + 1
    ends = np.cumsum(counts)
    for begin in range(0, total, 65536):
        if checkpoint is not None:
            checkpoint()
        end = min(begin + 65536, total)
        first = ends.searchsorted(begin, side='right')
        last = ends.searchsorted(end - 1, side='right')
        owners = np.arange(first, last + 1)
        source_starts = ends[owners] - counts[owners]
        repeats = np.minimum(ends[owners], end) - np.maximum(source_starts, begin)
        rows = np.repeat(owners, repeats)
        relative = np.arange(begin, end) - np.repeat(source_starts, repeats)
        cells = (y0[rows] + relative // widths[rows]) * nx + x0[rows] + relative % widths[rows]
        block = keys[begin:end]
        if packed:
            block[:] = cells
            block <<= triangle_bits
            block |= selected[rows].astype(np.uint64, copy=False)
        else:
            block['cell'] = cells
            block['triangle'] = selected[rows]
    keys.sort()
    if packed:
        separators = np.arange(cell_count + 1, dtype=np.uint64) << triangle_bits
        starts = keys.searchsorted(separators)
        keys &= np.uint64((1 << triangle_bits) - 1)
        return starts, keys.view(np.int64)
    starts = keys['cell'].searchsorted(np.arange(cell_count + 1))
    return starts, keys['triangle'].copy()


def _triangle_bounds(xy):
    """Write outward-rounded triangle bounds directly into the grid's final table."""
    bounds = np.empty((len(xy), 4), np.float64)
    low, high = bounds[:, :2], bounds[:, 2:]
    for operation, target, outward in ((np.minimum, low, -np.inf), (np.maximum, high, np.inf)):
        operation(xy[:, 0], xy[:, 1], out=target)
        operation(target, xy[:, 2], out=target)
        np.nextafter(target, outward, out=target)
    return bounds


class _ProjectedIndex:
    def __init__(self, objects, cp, margin, merge, grid_px, max_refs, stats, checkpoint=None):
        self.cp, self.grid_px = cp, grid_px
        self._query_cache = {}
        self._query_cache_bytes = 0
        self._query_cache_limit = 32 * 1024 * 1024
        self._query_cache_entry_limit = 4096
        self._stats = stats
        stats.update(query_cache_hits=0, query_cache_misses=0, query_cache_peak_array_bytes=0,
                     query_cache_peak_entries=0)
        self.xmin, self.ymin = -margin, -margin
        self.xmax, self.ymax = cp['width']+margin, cp['height']+margin
        self.nx = max(1, int(np.ceil((self.xmax-self.xmin)/grid_px)))
        self.ny = max(1, int(np.ceil((self.ymax-self.ymin)/grid_px)))
        _require(self.nx*self.ny <= max_refs, 'Analytic grid cell budget exceeded')
        from .compact_projected import prepare_index
        if prepare_index(self, objects, cp, merge, max_refs, stats, checkpoint):
            return
        all_xy, all_depth, all_vertices, all_domains = [], [], [], []
        all_support_vertices, all_source_objects, all_source_triangles = [], [], []
        self.offsets, self.domains, domain_ids = {}, {}, {}
        offset = 0
        for source_object_index, obj in enumerate(objects):
            if checkpoint is not None:checkpoint()
            oid = obj['id']
            key = ('group', obj['outline_group']) if merge and obj.get('outline_group') else ('object', oid)
            self.domains[oid] = domain_ids.setdefault(key, len(domain_ids))
            self.offsets[oid] = offset
            world = obj['world_vertices']
            homogeneous = np.column_stack((world, np.ones(len(world))))
            clip = homogeneous @ cp['view_projection'].T
            xy = (clip[:, :2]/clip[:, 3:4]+1)*[cp['width']/2, cp['height']/2]
            depth = -(homogeneous @ cp['view'].T)[:, 2]
            tri = np.asarray(obj['arrays']['triangles'])
            if len(tri):
                source_triangles = np.asarray(obj.get('index_source_triangles',
                                       np.arange(len(tri),dtype=np.int64)),dtype=np.int64)
                support_vertices = np.asarray(obj.get('index_support_vertices',tri),dtype=np.int64)
                _require(source_triangles.shape==(len(tri),) and support_vertices.shape==(len(tri),3)
                         and bool(np.all(source_triangles>=0)),
                         'Invalid index triangle/support mapping: '+str(oid))
                p = world[tri]
                n = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
                length = np.linalg.norm(n, axis=1)
                valid = length > 0
                culled = _triangle_culling(obj)
                if culled.any():
                    front = np.zeros(len(tri), dtype=bool)
                    front[valid] = (n[valid]/length[valid, None] @ cp['toward_camera']) > _NUMERIC_EPS
                    culled &= ~front
                stats['culled_triangles'] += int((valid & culled).sum())
                stats['world_degenerate_triangles'] += int((~valid).sum())
                keep = valid & ~culled
                all_xy.append(xy[tri[keep]])
                all_depth.append(depth[tri[keep]])
                if 'fan_vertex_base' in obj:
                    # Preserve the distinct vertex identities assigned by the depth clipper to each emitted fan.
                    first = offset + obj['fan_vertex_base'] + 3 * np.flatnonzero(keep)
                    all_vertices.append(first[:, None] + np.arange(3, dtype=np.int64))
                else:
                    all_vertices.append(tri[keep]+offset)
                all_support_vertices.append(support_vertices[keep]+offset)
                all_domains.append(np.full(int(keep.sum()), self.domains[oid], dtype=np.int32))
                all_source_objects.append(np.full(int(keep.sum()), source_object_index, dtype=np.int32))
                all_source_triangles.append(source_triangles[keep].astype(np.int32))
            offset += len(world)
            if 'fan_vertex_base' in obj:
                offset += 3 * len(tri)
        self.xy = np.concatenate(all_xy) if all_xy else np.empty((0, 3, 2))
        self.depth = np.concatenate(all_depth) if all_depth else np.empty((0, 3))
        self.vertices = np.concatenate(all_vertices) if all_vertices else np.empty((0, 3), dtype=np.int64)
        self.support_vertices = (np.concatenate(all_support_vertices) if all_support_vertices
                                 else np.empty((0, 3), dtype=np.int64))
        self.domain = np.concatenate(all_domains) if all_domains else np.empty(0, dtype=np.int32)
        self.source_object_index = np.concatenate(all_source_objects) if all_source_objects else np.empty(0, dtype=np.int32)
        self.source_triangle_index = np.concatenate(all_source_triangles) if all_source_triangles else np.empty(0, dtype=np.int32)
        del all_xy, all_depth, all_vertices, all_support_vertices, all_domains, all_source_objects, all_source_triangles
        stats['triangle_count'] = len(self.xy)
        if not len(self.xy):
            self.bounds = np.empty((0, 4))
            self.starts = np.zeros(self.nx*self.ny+1, dtype=np.int64)
            self.items = np.empty(0, dtype=np.int64)
            return
        self.bounds = _triangle_bounds(self.xy)
        lower, upper = self.bounds[:, :2], self.bounds[:, 2:]
        selected = np.flatnonzero((upper[:, 0] >= self.xmin) & (lower[:, 0] <= self.xmax)
                                  & (upper[:, 1] >= self.ymin) & (lower[:, 1] <= self.ymax))
        if checkpoint is not None:checkpoint()
        x0 = np.clip(np.floor((lower[selected, 0]-self.xmin)/grid_px), 0, self.nx-1).astype(np.int64)
        x1 = np.clip(np.floor((upper[selected, 0]-self.xmin)/grid_px), 0, self.nx-1).astype(np.int64)
        y0 = np.clip(np.floor((lower[selected, 1]-self.ymin)/grid_px), 0, self.ny-1).astype(np.int64)
        y1 = np.clip(np.floor((upper[selected, 1]-self.ymin)/grid_px), 0, self.ny-1).astype(np.int64)
        counts = (x1-x0+1)*(y1-y0+1)
        total = int(counts.sum())
        _require(total <= max_refs, 'Analytic triangle/grid-reference budget exceeded')
        self.starts, self.items = _grid_index(selected, x0, x1, y0, y1, self.nx, self.ny, counts, total, checkpoint)
        stats['grid_references'] = total
        stats['grid_bytes'] = int(self.items.nbytes+self.starts.nbytes)

    def query(self, ends):
        low = np.nextafter(np.minimum(ends[0],ends[1]), -np.inf)
        high = np.nextafter(np.maximum(ends[0],ends[1]), np.inf)
        x0 = self._cell(low[0], self.xmin, self.nx - 1)
        x1 = self._cell(high[0], self.xmin, self.nx - 1)
        y0 = self._cell(low[1], self.ymin, self.ny - 1)
        y1 = self._cell(high[1], self.ymin, self.ny - 1)
        key = (x0, x1, y0, y1)
        ids = self._query_cache.get(key)
        if ids is None:
            self._stats['query_cache_misses'] += 1
            chunks = [self.items[self.starts[y*self.nx+x]:self.starts[y*self.nx+x+1]]
                      for y in range(y0, y1+1) for x in range(x0, x1+1)]
            ids = np.unique(np.concatenate(chunks)) if chunks else np.empty(0, dtype=np.int64)
            # Cache only sorted candidates for a cell rectangle, never an
            # edge-specific exact AABB result or support exclusion.
            if ids.nbytes <= self._query_cache_limit:
                while self._query_cache and (self._query_cache_bytes+ids.nbytes > self._query_cache_limit
                        or len(self._query_cache) >= self._query_cache_entry_limit):
                    oldest = next(iter(self._query_cache))
                    self._query_cache_bytes -= self._query_cache.pop(oldest).nbytes
                self._query_cache[key] = ids
                self._query_cache_bytes += ids.nbytes
                self._stats['query_cache_peak_array_bytes'] = max(self._stats['query_cache_peak_array_bytes'], self._query_cache_bytes)
                self._stats['query_cache_peak_entries'] = max(self._stats['query_cache_peak_entries'], len(self._query_cache))
        else:
            self._stats['query_cache_hits'] += 1
        b = self.bounds[ids]
        return ids[(b[:, 2] >= low[0]) & (b[:, 0] <= high[0])
                   & (b[:, 3] >= low[1]) & (b[:, 1] <= high[1])]

    def _cell(self, value, start, last):
        cell = np.floor((value-start)/self.grid_px)
        if cell < 0:
            return 0
        if cell > last:
            return last
        return int(cell)


def _triangle_intervals(index, ids, ends, depths, interval, stats, checkpoint=None):
    """Single-edge adapter to the shared pair kernel, preserving result order."""
    from .analytic_batches import triangle_intervals_batch
    count = len(ids)
    result = triangle_intervals_batch(
        index, ids,
        np.broadcast_to(np.asarray(ends, dtype=np.float64), (count, 2, 2)),
        np.broadcast_to(np.asarray(depths, dtype=np.float64), (count, 2)),
        np.broadcast_to(np.asarray(interval, dtype=np.float64), (count, 2)),
        stats, checkpoint=checkpoint,
    )
    return result[:5]


def _edge_interval_batches(index, edge_records, cp, margin, max_pairs, batch_edges, stats, checkpoint=None,
                           *, max_pieces=100_000, semantic=False, coverage_batch=None):
    """Bounded pair batches, source order and scalar geometry-error diagnosis.

    Failures never produce accepted partial output. Query/budget lookahead and
    domain evaluation can change which error is encountered first overall.
    """
    from .analytic_batches import triangle_intervals_for_edges
    from .native_intervals import library_for_batches, merge_edges

    library = library_for_batches()
    pending, pair_count = [], 0
    pair_limit = 250_000

    def solve(rows):
        if checkpoint is not None:checkpoint()
        counts = np.asarray([len(row[2]) for row in rows], dtype=np.int64)
        owners = np.repeat(np.arange(len(rows)), counts)
        ids = np.concatenate([row[2] for row in rows])
        xy = np.asarray([row[0]['xy'] for row in rows], dtype=np.float64)
        depths = np.asarray([row[0]['depth'] for row in rows], dtype=np.float64)
        intervals = np.asarray([row[1] for row in rows], dtype=np.float64)
        before = dict(stats)
        try:
            result = triangle_intervals_for_edges(
                index, ids, owners, xy, depths, intervals, stats, library=library, checkpoint=checkpoint,
            )
        except UnresolvedVisibility:
            # Batched stages can encounter a later source's failure first.
            # Replay in original source order only to locate the first error;
            # no partial successful result is returned or substituted.
            stats.clear(); stats.update(before)
            for i, (edge, interval, selected_ids) in enumerate(rows):
                try:
                    _triangle_intervals(index, selected_ids, xy[i], depths[i], interval, stats,checkpoint)
                except UnresolvedVisibility as error:
                    error.visibility_context = dict(object_id=edge['object_id'], edge_id=edge['edge_id'],
                        stage='batched_geometry_scalar_failure_replay', interval=list(interval))
                    raise
            raise
        filtered_ids, lo, hi, g0, g1, pair_rows = result
        _require(bool(np.all(np.diff(pair_rows) > 0)), 'Pair kernel changed source order')
        result_counts = np.bincount(owners[pair_rows], minlength=len(rows))
        starts = np.r_[0, np.cumsum(result_counts)]
        unresolved = np.zeros(len(filtered_ids), dtype=bool)
        try:
            flo, fhi, front = _clip_positive(-g0, -g1, lo, hi, strict=True, unresolved=unresolved)
        except UnresolvedVisibility:
            for i, (edge, interval, _) in enumerate(rows):
                selection = slice(int(starts[i]), int(starts[i+1]))
                try:
                    _clip_positive(-g0[selection], -g1[selection], lo[selection], hi[selection],
                                   strict=True, unresolved=np.zeros(int(result_counts[i]), dtype=bool))
                except UnresolvedVisibility as error:
                    error.visibility_context = dict(object_id=edge['object_id'], edge_id=edge['edge_id'],
                        stage='batched_forward_scalar_failure_replay', interval=list(interval))
                    raise
            raise
        stats['triangle_pair_batches'] += 1
        stats['largest_pair_batch'] = max(stats['largest_pair_batch'], len(ids))
        replay = np.bincount(owners[pair_rows[unresolved]], minlength=len(rows)) if unresolved.any() else None
        merged = None
        hidden = None
        if library is not None and replay is None:
            back_inputs = (lo, hi, g0, g1) if semantic else None
            domain_inputs = None
            if semantic and getattr(library, 'certify_visible_domains', None) is not None:
                domain_inputs = (index.domain[filtered_ids],
                                 np.asarray([index.domains[row[0]['object_id']] for row in rows], np.int32),
                                 np.asarray([row[0].get('local_surface_domain_both_sides', False)
                                             for row in rows], np.uint8))
            merged = merge_edges(library, starts, flo, fhi, front, intervals, max_pieces, back_inputs,
                                 checkpoint, domain_inputs=domain_inputs)
            if coverage_batch is not None:
                hidden = coverage_batch(library, index, [row[0] for row in rows], starts, intervals,
                                        filtered_ids, lo, hi, flo, fhi, front)
        for i, (edge, interval, _) in enumerate(rows):
            selection = slice(int(starts[i]), int(starts[i+1]))
            if replay is not None and replay[i]:
                front[selection] = _certify_front_coverage(
                    index, filtered_ids[selection], edge, interval, lo[selection], hi[selection],
                    g0[selection], g1[selection], flo[selection], fhi[selection], front[selection],
                    unresolved[selection], stats, checkpoint=checkpoint)
            visible_result = merged[i] if merged is not None else None
            hidden_result = hidden if hidden is None or hidden is True else (hidden, i)
            yield (edge, interval, *(a[selection] for a in (filtered_ids, lo, hi, g0, g1, flo, fhi, front)),
                   visible_result, hidden_result)

    from .native_grid import discover

    for edge, xy, interval, ids in discover(
            library, index, edge_records, cp, margin, max_pairs, stats, checkpoint):
        if pending and (len(pending) >= batch_edges or pair_count+len(ids) > pair_limit):
            yield from solve(pending)
            pending, pair_count = [], 0
        if len(ids) > pair_limit:
            # Preserve the previously supported large-single-edge path instead
            # of creating a new input rejection for a batching resource limit.
            stats['oversized_scalar_edges'] += 1
            result = _triangle_intervals(index, ids, xy,
                     np.asarray(edge['depth'], dtype=np.float64), interval, stats,checkpoint)
            filtered_ids, lo, hi, g0, g1 = result
            yield (edge, interval, *result, *_front_intervals(
                index, filtered_ids, edge, interval, lo, hi, g0, g1, stats, checkpoint=checkpoint), None, None)
        else:
            pending.append((edge, interval, ids)); pair_count += len(ids)
    if pending:
        yield from solve(pending)


def visible_segments(objects, edge_records, camera, sample_step_px=.25, ray_epsilon=1e-6,
                     line_categories=None, merge_outline_groups=False, *, index_objects=None,
                     grid_px=4, max_grid_refs=20_000_000, max_pairs=10_000_000,
                     max_pieces=100_000, batch_edges=256, _coverage_sink=None, _coverage_batch=None,
                     checkpoint=None,_compact=False):
    cp = _camera_parameters(camera)
    _require(line_categories is None or (isinstance(line_categories, (list, tuple)) and len(line_categories)>0
             and all(x in ('outline', 'object') for x in line_categories)), 'Invalid analytic line categories')
    _require(type(merge_outline_groups) is bool, 'merge_outline_groups must be boolean')
    _require(type(grid_px) is int and grid_px>0 and all(type(v) is int and v>0 for v in (max_grid_refs,max_pairs,max_pieces)), 'Invalid analytic budgets')
    _require(type(batch_edges) is int and batch_edges > 0, 'batch_edges must be a positive integer')
    margin = float(camera.get('margin_px', 0))
    _require(np.isfinite(margin) and margin>=0, 'Invalid analytic viewport margin')
    stats = dict(method='projected_affine_intervals_experimental', edge_count=len(edge_records),
                 projected_tangent_policy=camera.get('projected_tangent_policy','reject'),
                 triangle_count=0, grid_px=grid_px, grid_references=0, grid_bytes=0,
                 pairs=0, support_pairs_excluded=0, world_degenerate_triangles=0,
                 projected_zero_area_events=0, culled_triangles=0, exact_predicate_fallbacks=0,
                 single_domain_unions=0,
                 batch_edges=batch_edges, triangle_pair_batches=0, largest_pair_batch=0, oversized_scalar_edges=0,
                 offscreen_rejected=0, segments=0, no_physical_ray_offset=True,
                 compatibility_arguments_unused=dict(sample_step_px=sample_step_px,ray_epsilon=ray_epsilon),
                 reference_kernel_equivalence=False,
                 limitations=['Orthographic solid surfaces only',
                              'Projected float64 input; filtered rational predicates do not recover source precision',
                              'Projected collinear faces and unresolved source-depth/domain ties fail closed',
                              'No temporal AA or optical transparency'])
    started = time.perf_counter()
    index = _ProjectedIndex(objects if index_objects is None else index_objects,
                            cp, margin, merge_outline_groups, grid_px, max_grid_refs, stats,checkpoint)
    if _coverage_sink is not None:
        stats['index_seconds'] = time.perf_counter()-started
        stats['identity_columns_bytes'] = int(index.source_object_index.nbytes+index.source_triangle_index.nbytes)
    from .native_intervals import CertifiedVisible
    semantic = line_categories is not None
    output = []
    for ordinal,(edge, interval, ids, lo, hi, g0, g1, flo, fhi, front, merged, hidden) in enumerate(
            _edge_interval_batches(index, edge_records, cp, margin, max_pairs, batch_edges, stats,
                                   checkpoint, max_pieces=max_pieces, semantic=semantic,
                                   coverage_batch=_coverage_batch)):
        if checkpoint is not None and ordinal%128==0:checkpoint()
        if not _compact:
            xy, world, depth = (np.asarray(edge[k], dtype=np.float64) for k in ('xy','world','depth'))
        back_ranges = None
        if merged is None:
            blocked = union_intervals(zip(flo[front], fhi[front]), max_pieces=max_pieces)
            visible = _subtract_unioned(float(interval[0]), float(interval[1]), blocked, max_pieces)
        else:
            blocked, visible, back_ranges = merged
        if _coverage_sink is not None and hidden is not True:
            if hidden is None:
                _coverage_sink(index, edge, interval, ids, lo, hi, flo, fhi, front, blocked, visible)
            else:
                _coverage_sink(index, edge, interval, ids, lo, hi, flo, fhi, front, blocked, visible,
                               prepared=hidden)
        if not visible:
            continue
        same_domain = index.domains[edge['object_id']]
        regions = []
        if not semantic:
            regions = [(a,b,None) for a,b in visible]
        elif edge.get('local_surface_domain_both_sides',False):
            regions = [(a,b,'object') for a,b in visible]
        elif isinstance(back_ranges, CertifiedVisible):
            regions = back_ranges.regions
            stats['single_domain_unions'] += back_ranges.single_domain_unions
        elif not len(ids):
            regions = [(a,b,'outline') for a,b in visible]
        else:
            if back_ranges is None:
                try:
                    back_ranges = _visible_back_intervals(
                        g0, g1, lo, hi, index.domain[ids], same_domain, visible, stats)
                except UnresolvedVisibility as error:
                    error.visibility_context = dict(object_id=edge['object_id'], edge_id=edge['edge_id'],
                        source_vertices=list(map(int, edge['vertex_ids'])), stage='visible_back_categories')
                    raise
            blo, bhi, back = back_ranges
            # The gap and hit depth have the same ordering for this source edge.
            # Only visible domains need resolving; obscured ambiguous ties do
            # not invalidate an otherwise well-defined foreground result.
            for start, end in visible:
                candidates = []
                for j in np.flatnonzero(back & (bhi>start) & (blo<end)):
                    candidates.append(dict(lo=max(start,float(blo[j])),hi=min(end,float(bhi[j])),
                                           a=float(g0[j]),b=float(g1[j]-g0[j]),id=int(ids[j]),domain=int(index.domain[ids[j]])))
                try:
                    if candidates and all(c['domain'] == candidates[0]['domain'] for c in candidates):
                        # Every possible nearest surface has the same domain.
                        # Identity crossings are irrelevant to this caller's
                        # categorical output. Do not apply this to mixed foreign
                        # domains: their surviving depth ties must still fail.
                        _require(all(np.isfinite(c['a']) and np.isfinite(c['b']) for c in candidates),
                                 'Nonfinite affine depth in single-domain coverage')
                        covered = union_intervals(((c['lo'], c['hi']) for c in candidates), max_pieces=max_pieces)
                        envelope = [dict(lo=a, hi=b, domain=candidates[0]['domain']) for a,b in covered]
                        stats['single_domain_unions'] += 1
                    else:
                        envelope = domain_envelope(candidates, max_pieces=max_pieces)
                except UnresolvedVisibility as error:
                    error.visibility_context = dict(object_id=edge['object_id'],edge_id=edge['edge_id'],
                        source_vertices=list(map(int,edge['vertex_ids'])),visible_interval=[start,end],
                        source_domain=same_domain,candidates=candidates)
                    raise
                cursor = start
                for piece in envelope:
                    if piece['lo']>cursor:
                        regions.append((cursor,piece['lo'],'outline'))
                    regions.append((piece['lo'],piece['hi'],'object' if piece['domain']==same_domain else 'outline'))
                    cursor = piece['hi']
                if cursor<end:
                    regions.append((cursor,end,'outline'))
        selected = []
        for a,b,category in regions:
            if semantic and category not in line_categories:
                continue
            if selected and selected[-1][2]==category and selected[-1][1]==a:
                selected[-1]=(selected[-1][0],b,category)
            else:
                selected.append((a,b,category))
        if not selected:
            continue
        u0,u1=float(edge.get('u0',0)),float(edge.get('u1',1))
        for a,b,category in selected:
            if _compact:
                output.append((edge,category,u0+a*(u1-u0),u0+b*(u1-u0)))
                continue
            ts=np.asarray([a,b])
            row={k:edge[k] for k in ('object_id','edge_id','kind','vertex_ids','original_edge_id',
                                     'local_surface_domain_both_sides','local_surface_domain_side_counts') if k in edge}
            if semantic:
                row['line_type']=category
            row.update(source=edge.get('source',(edge['object_id'],edge['edge_id'],edge['kind'])),
                       xy=xy[0]+ts[:,None]*(xy[1]-xy[0]),world=world[0]+ts[:,None]*(world[1]-world[0]),
                       depth=depth[0]+ts*(depth[1]-depth[0]),u0=u0+a*(u1-u0),u1=u0+b*(u1-u0),
                       visibility_method='projected_affine_intervals_experimental')
            output.append(row)
    stats['segments']=len(output)
    return output, stats

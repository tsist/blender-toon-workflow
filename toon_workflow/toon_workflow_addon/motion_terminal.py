# SPDX-License-Identifier: GPL-3.0-or-later
"""One pressure contour for a foreshortened fast tip and its slower root.

Work only on this exposure's visible screen samples. The stem is the slower
part sharing an actual boundary with the tip. Neither a count of branches nor
a particular ordering of stem, joint and tip in the image is required.
"""
import math
from dataclasses import dataclass, replace

import numpy as np

from .motion_stretch import (_norm, _dot, _local, _project, _flat, _sat, _soft,
                             _over, _stable, _ceiling)
from .motion_strike import _mixed_edge


def _inset(mask, margin):
    """Square distance ball. All texels in the footprint must be safe."""
    n = margin * 2 + 1
    table = np.pad(mask, ((margin+1, margin),) * 2).cumsum(0).cumsum(1)
    total = table[n:, n:] + table[:-n, :-n] - table[n:, :-n] - table[:-n, n:]
    return total == n*n


@dataclass
class _Part:
    width: float
    reach: float
    pressure: float
    stem_key: int
    donor: tuple
    end: tuple
    stem: tuple
    stem_safe: tuple
    contact: tuple


def _fraction(mask, phase, group=None):
    """Interpolate the inset area in physical pixels, before thresholding."""
    lower = int(phase)
    t = phase-lower

    def area(k):
        interior = _inset(mask, k)
        return np.count_nonzero(interior if group is None else (group & interior))

    return ((1.-t)*area(lower)+t*area(lower+1))/np.count_nonzero(
        mask if group is None else group)


def _recover(src, p, role, arc, region, mask, other, samples):
    """Reconstruct only where angular samples are sparser than the screen.

    Dilation is confined to real, equally directed, visible pixels of the
    original identities. A gap in screen space is always a barrier.
    """
    thickness = arc.step * max(1., float(arc.metric(np.min(samples))))
    if thickness <= 1.:
        return
    y0, x0 = region[0].start, region[1].start
    row, col = np.indices(mask.shape, dtype='f')
    s, d = _local(*arc.frame, col+x0, row+y0)
    field = src['vector'][region][..., :2]
    theta = s/arc.radius
    toward = np.cos(theta)*_dot(field, arc.u)+np.sin(theta)*_dot(field, arc.n)
    speed = _norm(field)
    dev = np.abs(src['depth'][region]/p.depth-1.)
    obj = src['obj'][region]
    belong = (src['role'][region]==role) & (src['coverage'][region]>.32)
    belong &= (toward>.62*speed) & (speed>.32*_norm(p.back)*np.sqrt(np.maximum(.01, arc.metric(d))))
    allowed = (belong & (obj==p.key) & (dev<.11),
               belong & np.isin(obj, np.unique(obj[other])) & (dev<.062))
    # Never grow past the footprint of a single angular sample.
    for _ in range(math.ceil(.71*thickness)):
        for part, legal in zip((mask, other), allowed):
            reach = ~_inset(~part, 1)
            reach[[0, -1], :] = False
            reach[:, [0, -1]] = False
            part |= reach & legal


def _support(src, p, surface, role, look, factor):
    arc = surface[0]
    scale = arc.scale
    speed = float(_norm(p.back))
    after = float(_norm(p.forward))
    align = -float(_dot(p.back, p.forward)) / max(.01, speed*after)
    if (p.power < .20 or speed*factor < max(28., look['threshold'])*scale
            or after < .20*speed or align <= .15):
        return
    x, y = surface[-2:]
    own = src['obj'][y, x] == p.key
    if not own.any() or own.all():
        return
    # Remove duplicated samples from the angular grid before taking moments.
    h, w = src['role'].shape
    pad = 2+math.ceil(arc.step*1.5)
    x0 = max(0, int(x.min())-pad)
    y0 = max(0, int(y.min())-pad)
    region = (slice(y0, min(h, int(y.max())+pad+1)), slice(x0, min(w, int(x.max())+pad+1)))
    mask = np.zeros(src['role'][region].shape, bool)
    other = np.zeros_like(mask)
    mask[y[own]-y0, x[own]-x0] = True
    other[y[~own]-y0, x[~own]-x0] = True
    _recover(src, p, role, arc, region, mask, other, _local(*arc.frame, x, y)[1])
    area = int(mask.sum())
    width = math.sqrt(area)
    # At larger apparent sizes the ordinary fork detector can resolve each
    # separate interval; a handful of subpixel scraps is not a solid end.
    if not 12.*scale < width < 28.*scale:
        return
    margin = max(1, round(1.5*scale))
    inset = _inset(mask, margin)
    # A fractional thickness test cannot guarantee an actual donor at
    # the rounded filter radius, especially on perforated silhouettes.
    if not inset.any():
        return
    fraction = _fraction(mask, 1.5*scale)
    if not .30 < fraction < .665:
        return

    def pixels(m):
        row, col = np.where(m)
        return col+x0, row+y0

    a, b = pixels(other & ~_inset(~mask, 1))
    if len(a) < .34*width:
        return
    keys, counts = np.unique(src['obj'][b, a], return_counts=True)
    stem = keys[np.argmax(counts)]
    if np.max(counts) < .34*width:
        return
    a, b = pixels(other)
    other[b-y0, a-x0] = (src['obj'][b, a] == stem) & (src['role'][b, a] == role)
    arm_area = int(other.sum())
    if arm_area < .45*area:
        return
    stem_core = _inset(other, margin)
    # The fast end may occlude the middle of the stem. Test thickness
    # on the common outline but count only actual visible stem samples.
    if _fraction(mask | other, 1.5*scale, other) < fraction+.085:
        return
    x, y = pixels(mask)
    a, b = pixels(other)
    terminal_speed = np.median(_norm(src['vector'][y, x, :2]))
    stem_speed = np.median(_norm(src['vector'][b, a, :2]))
    if terminal_speed < 1.16*stem_speed or terminal_speed < .68*speed:
        return
    contact = pixels(mask & ~_inset(~other, 1))
    if len(contact[0]) < .3*width:
        return
    travel = (.80*speed+.20*min(after, speed*1.3))*factor
    drive = (p.power * _flat((travel/width-.84)/.89)
             * _flat((align-.15)/.45) * _flat((after/speed-.16)/.46))
    gain = look['fill']*look['strength']*look['stretch']
    pressure = float(drive*min(1., gain))
    arc_length = 2.*arc.radius*math.asin(min(.68, travel/(2.*arc.radius)))
    reach = min(.86*arc_length*look['length']*drive*gain, 3.72*width, 1.29*arc.radius)
    if reach < .26*width or pressure < .13:
        return

    # A common inscribed square contains every bilinear fetch of the distal
    # field. Distances are measured to all material boundaries and holes.
    k, j = pixels(inset)
    ids, counts = np.unique(src['mat'][j, k], return_counts=True)
    material = ids[np.argmax(counts)]
    safe = np.zeros_like(mask)
    safe[y-y0, x-x0] = ((src['coverage'][y, x] > .94)
                        & (src['mat'][y, x] == material) & (src['role'][y, x] == role)
                        & (np.abs(src['depth'][y, x]/p.depth-1.) < .055))
    core = _inset(safe, margin)
    if not core.any():
        return
    pos = margin
    while pos < .55*width:
        inner = _inset(core, 1)
        if not inner.any():
            break
        core = inner
        pos += 1
    cx, cy = pixels(core)
    centre = np.argmin((cx-k.mean())**2 + (cy-j.mean())**2)
    donor = (float(cx[centre]), float(cy[centre]), float(pos)-.51)
    i, j = pixels(stem_core)
    ok = (src['coverage'][j, i] > .92) & (np.abs(src['depth'][j, i]/p.depth-1.) < .065)
    if not ok.any():
        return
    return _Part(width, float(reach), pressure, int(stem), donor, (x, y),
                 (a, b), (i[ok], j[ok]), contact)


def _extremes(arc, rows, s, d):
    """First and last occupied positions on each streamline."""
    row = np.rint((d-rows[0])/arc.step).astype('i').clip(0, len(rows)-1)
    lo = np.full(len(rows), np.inf, 'f')
    hi = -lo
    np.minimum.at(lo, row, s)
    np.maximum.at(hi, row, s)
    ok = np.isfinite(lo)
    return (np.interp(rows, rows[ok], lo[ok]).astype('f'),
            np.interp(rows, rows[ok], hi[ok]).astype('f'))


def _edge_ownership(src, p, role, x, y, possible):
    """Resolve an incomplete matte using the centre depth and *both* flows.

    EEVEE can exhaust the two stored ID slots on a three-surface edge.
    Even the dominant stored ID need not own the data passes. Require two
    adjacent samples of this end plus a distinct, demonstrably deeper
    recorded neighbour. A coverage gap alone is never sufficient.
    """
    confirmed = np.zeros_like(possible)
    if 'alt_obj' not in src or 'alt_coverage' not in src or not possible.any():
        return confirmed
    indices = np.flatnonzero(possible)
    i, j = x.ravel()[indices], y.ravel()[indices]
    label = src['role'][j, i]
    weight = src['coverage'][j, i]
    second = src['alt_coverage'][j, i]
    other = src['alt_obj'][j, i]
    obj = src['obj'][j, i]
    z = src['depth'][j, i]
    v = src['vector'][j, i]
    speed = float(_norm(p.back))
    pair = (other == p.key) & (second >= .35) & (weight+second > .90)
    missing = (second > 0.) & (weight+second < .50)
    test = ((pair | missing) & (weight <= .65) & ((label == 0) | (label == 1))
            & (obj != p.key) & (np.abs(z/p.depth-1.) < .049)
            & (_norm(v[:, :2]-p.back) < .35*speed))
    if not test.any():
        return confirmed
    i, j, z, v, obj, other, indices = [a[test] for a in (i, j, z, v, obj, other, indices)]
    h, w = src['role'].shape
    support = np.zeros(len(i), 'i')
    far = np.zeros(len(i), bool)
    strong = np.zeros(len(i), bool)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        a, b = (i+dx).clip(0, w-1), (j+dy).clip(0, h-1)
        label = src['role'][b, a]
        point = src['obj'][b, a]
        depth = src['depth'][b, a]
        quality = src['coverage'][b, a]
        delta = src['vector'][b, a]-v
        own = ((label == role) & (point == p.key) & (quality > .61)
               & (np.abs(depth-z) < .005*p.depth)
               & (_norm(delta[:, :2]) < .05*speed)
               & (_norm(delta[:, 2:]) < .07*speed))
        support += own
        strong |= own & (quality > .9)
        far |= (((label == 0) | (label == 1)) & (depth > 1.012*p.depth)
                & ((point == obj) | (point == other)))
    confirmed.flat[indices[(support >= 2) & strong & far]] = True
    return confirmed


def _limits(src, p, part, role, arc, rows, starts, ends):
    """Stop at the first foreground sample on each streamline."""
    h, w = src['role'].shape
    # One step in angle can cross more than a pixel on an outer row.
    # Bound the screen-space chord before looking up the first blocker.
    step = min(arc.step, .99/max(1., float(arc.metric(rows.min()))))
    steps = np.arange(0., max(0., (ends-starts).max())+step, step, dtype='f')
    s = starts[:, None]+steps
    x, y = _project(*arc.frame, s, rows[:, None])
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x = np.rint(x).astype('i').clip(0, w-1)
    y = np.rint(y).astype('i').clip(0, h-1)
    obj = src['obj'][y, x]
    z = src['depth'][y, x]
    label = src['role'][y, x]
    v = src['vector'][y, x, :2]
    member = ((label == role) & ((obj == p.key) | (obj == part.stem_key))
              & (np.abs(z/p.depth-1.) < .066) & (_dot(v, p.back) > .16*_dot(p.back, p.back)))
    block = (valid & ~member & ((label == 4) | (z < p.depth)
             | ((label == role) & (z < 1.012*p.depth))))
    _mixed_edge(src, p, role, x, y, block, scene=(0, 1))
    block &= ~_edge_ownership(src, p, role, x, y, block)
    stop = np.where(block.any(axis=1), starts+steps[np.argmax(block, axis=1)]-arc.scale, 1.e5)
    minimum = min(0., float(starts.min())-arc.scale)
    return _ceiling(stop-minimum, 5.*arc.step)+minimum


def _screen(arc, rows, start, end, shape):
    h, w = shape
    s = start + (end-start) * np.linspace(0., 1., 12, dtype='f')[:, None]
    x, y = _project(*arc.frame, s, rows[None, :])
    pad = 5*arc.scale
    a = max(0, int(x.min()-pad))
    b = min(w, int(x.max()+pad)+1)
    l = max(0, int(y.min()-pad))
    r = min(h, int(y.max()+pad)+1)
    if b <= a or r <= l:
        return
    u, v = _local(*arc.frame, np.arange(a, b, dtype='f')[None, :],
                  np.arange(l, r, dtype='f')[:, None])
    j, i = np.where((v >= rows[0]) & (v <= rows[-1]))
    if not len(i):
        return
    return i+a, j+l, u[j, i], v[j, i]


def _pigment_path(src, arc, part, rows, arm, m, n, seed):
    """Trace one narrow, ordered path *inside* the visible stem.

    The cost of a material break, an isolated dark texel and a position
    jump is paid along a common path, not by a separate winner on each row.
    Candidate sets never contain the terminal, a different object or air.
    """
    scale = arc.scale
    x, y = part.stem_safe
    material = src['mat'][y, x]
    colour = np.sqrt(np.clip(src['color'][y, x, :3], 0., 4.)).astype('f')
    trail = []
    prev = None
    for row, depth in enumerate(rows):
        across = (n-depth)/scale
        offset = (arm[row]-m)*arc.metric(depth)/scale
        options = np.flatnonzero((np.abs(across) < 1.36) & (offset > 0.) & (offset < 7.))
        if not len(options):
            options = seed[row:row+1]
        cost = .20*(offset[options]-2.65)**2 + .73*across[options]**2
        parent = None
        if prev is not None:
            a, b = options[:, None], prev[None, :]
            step = np.hypot(m[a]-m[b], n[a]-n[b])/scale
            contrast = np.linalg.norm(colour[a]-colour[b], axis=-1)
            transit = (path[None, :] + .72*step + 3.2*contrast
                       + 6.*(material[a] != material[b]))
            parent = np.argmin(transit, axis=1)
            cost = cost + transit[np.arange(len(options)), parent]
        trail.append((options, parent))
        path = cost-cost.min()
        prev = options
    donor = np.empty(len(trail), 'i')
    state = int(np.argmin(path))
    for i in range(len(trail)-1, -1, -1):
        options, parent = trail[i]
        donor[i] = options[state]
        if i:
            state = parent[state]
    return donor


def _pressure(arc, part, look, src):
    """Fit a swept, tapered cap and a shorter bulge on the attached stem."""
    w = part.width
    scale = arc.scale
    u, v = _local(*arc.frame, *part.end)
    a, b = _local(*arc.frame, *part.stem)
    contact, seam = _local(*arc.frame, *part.contact)
    centre, core = _local(*arc.frame, *part.donor[:2])
    # Lateral order can disappear entirely. The fast tip keeps its centre
    # even if the slower stem is projected directly behind it.
    side = .65*v.mean()+.35*core
    nearby = np.exp(-((a-contact.mean())**2 + (b-seam.mean())**2)/(1.19*w)**2)
    near = np.average(b, weights=nearby)
    bias = float(np.tanh((near-side)/(.63*w)))
    sign = 1. if bias >= 0. else -1.
    side -= .115*w*bias
    half = np.clip(look['width']*scale/(.91*w), .55, 1.46)
    size = .49+.51*math.sqrt(part.pressure)
    root = float(.66*u.mean()+.34*centre)
    last = float(np.percentile(u, 92))
    end = min(last+part.reach, 1.49*arc.radius)
    breadth = min(.78*w, .55*(v.max()-v.min()))*size*half
    # Limit the extension of a real trailing branch. A foreshortened
    # silhouette does not acquire imaginary separated fingertips.
    finger = .69*np.abs(v-side).max()
    letter = min(.76*w, finger, .82*np.max(sign*(side-v)))
    shoulder = side+sign*min(1.33*w, max(.69*w, abs(near-side)*.87))
    lower = max(float(arc.d[0]), min(v.min(), shoulder-1.04*w)-scale)
    upper = min(float(arc.d[-1]), max(v.max(), shoulder+1.04*w)+scale)
    rows = np.arange(lower, upper+arc.step*.5, arc.step, dtype='f')
    front, back = _extremes(arc, rows, u, v)
    fore, arm = _extremes(arc, rows, a, b)
    k = max(1, round(1.35*scale/arc.step))
    # For pigment on the stem choose a *real* interior texel on the
    # same local section. Never march across an air gap to a different run.
    m, n = _local(*arc.frame, *part.stem_safe)
    column = np.rint((n-rows[0])/arc.step).astype('i')
    valid = (column >= 0) & (column < len(rows))
    last_id = np.full(len(rows), -1, 'i')
    order = np.argsort(m[valid], kind='stable')
    last_id[column[valid][order]] = np.flatnonzero(valid)[order]
    available = last_id >= 0
    if not available.any():
        return
    ix = np.flatnonzero(available)
    closest = ix[np.argmin(np.abs(rows[:, None]-rows[ix][None, :]), axis=1)]
    donor = _pigment_path(src, arc, part, rows, arm, m, n, last_id[closest])
    arm_quality = _flat((3.15*scale-np.abs(n[donor]-rows))/(1.6*scale))
    arm_quality *= _flat((.44*w-np.abs(arm-m[donor]))/(.20*w))
    arm_quality *= _flat((arm-fore)/(3.*scale))
    # Arm and hand share one pressure direction. If the sleeve is already
    # nearly as far back as the point, round it off instead of adding a horn.
    spread = np.maximum(0., 1.-np.abs(rows-shoulder)/(.91*w*half))
    distance = _sat((end-arm)/max(1., part.reach))
    lift = (.10+.33*distance)*part.reach*(spread**2.35)*abs(bias)
    lift *= _flat((rows-b.min())/(.35*w))*_flat((b.max()-rows)/(.35*w))
    lift *= _flat((np.abs(rows-side)-.22*w)/(.39*w))
    # The valley between the two pressure fronts should not pinch
    # into an isolated flap. Close it in the direction of travel where
    # the attachment genuinely occupies the same rows.
    radial = (rows-side)*sign
    span = abs(shoulder-side)
    together = _flat(radial/max(.01, span)) * _flat((span-radial)/(.38*w))
    shared = np.minimum(np.maximum(0., end-arm), part.reach)*abs(bias)
    lift = np.maximum(lift, shared*together*.39*_sat((arm-fore)/(.49*w)))
    outline = _soft(arm+lift, k)
    gain = np.minimum(arm_quality, _flat(lift/(1.8*scale)))
    gain *= _flat((outline-arm+.25*scale)/(1.18*scale))
    low = v.min()
    high = v.max()
    start = np.where((rows >= low) & (rows <= high), front+.9*scale, arm-1.2*scale)
    limit = np.maximum(outline+2.*scale, end+part.reach*.20)
    return (rows, start, limit, front, back, arm, outline, gain, donor,
            side, bias, root, end, breadth, letter, low, high)



def _wrist_strip(src, arc, part):
    """Follow one visible section from the joint into the slower surface.

    Start at a real contact. Both sides of every bilinear sample have to
    belong to the visible stem. Never infer a hidden stripe from another
    object, an earlier picture, a palette or the name of a material.
    """
    w = part.width
    drive = _flat((part.pressure-.23)/.46)*_flat((part.reach/w-.55)/1.06)
    if drive < .02:
        return
    x, y = part.stem
    ok = src['coverage'][y, x] > .94
    x, y = x[ok], y[ok]
    if not len(x):
        return
    cx, cy = part.contact
    # Prefer rays pointing toward the observed, thicker portion of the limb.
    centre = np.array([np.mean(cx), np.mean(cy)], 'f')
    offset = np.stack((x-centre[0], y-centre[1]), 1)
    local = np.exp(-np.sum(offset**2, axis=1)/(1.13*w)**2)
    direction = np.average(offset, axis=0, weights=local)
    if _norm(direction) < .08*w:
        return
    section = np.stack((cx, cy), 1).astype('f')
    pos, _ = _local(*arc.frame, cx, cy)
    order = np.argsort(pos, kind='stable')
    section = section[order[np.linspace(0, len(order)-1, min(len(order), 36)).round().astype('i')]]
    angles = math.atan2(direction[1], direction[0])+np.linspace(-1.18, 1.18, 21, dtype='f')
    dx, dy = np.cos(angles), np.sin(angles)
    # Distinct rays advance at approximately half-pixel spacing.
    steps = np.linspace(.5, 1.03*w, max(24, math.ceil(w*1.9)), dtype='f')
    sx = section[:, None, None, 0]+dx[None, :, None]*steps
    sy = section[:, None, None, 1]+dy[None, :, None]*steps
    height, width = src['depth'].shape
    x0 = max(0, int(x.min())-1)
    y0 = max(0, int(y.min())-1)
    valid = np.zeros((int(y.max())-y0+2, int(x.max())-x0+2), bool)
    valid[y-y0, x-x0] = True
    i, j = np.floor(sx).astype('i')-x0, np.floor(sy).astype('i')-y0
    ok = (i >= 0) & (j >= 0) & (i+1 < valid.shape[1]) & (j+1 < valid.shape[0])
    i = np.clip(i, 0, valid.shape[1]-2)
    j = np.clip(j, 0, valid.shape[0]-2)
    ok &= valid[j,i] & valid[j+1,i] & valid[j,i+1] & valid[j+1,i+1]
    first = np.argmax(ok, axis=2)
    indices = np.arange(len(steps))
    ahead = indices >= first[..., None]
    inside = ahead & np.logical_and.accumulate(ok | ~ahead, axis=2)
    counts = inside.sum(axis=2)
    usable = (counts >= .44*len(steps)) & (steps[first] <= .30*w)
    if not usable.any():
        return
    # Sharp, supported chromatic transitions within a continuous section
    # describe the local trim. Length and perpendicularity prevent grazing.
    a = np.clip(np.rint(sx).astype('i'), 0, width-1)
    b = np.clip(np.rint(sy).astype('i'), 0, height-1)
    # The bilinear inset may legitimately begin a few samples after the
    # joint. Require the *approach* to stay on this visible pair as well.
    # A thin occluder can split a ray even when the sleeve stays connected.
    ex, ey = part.end
    tx, ty = part.stem
    left, top = min(ex.min(), tx.min()), min(ey.min(), ty.min())
    right, bottom = max(ex.max(), tx.max()), max(ey.max(), ty.max())
    pair = np.zeros((bottom-top+1, right-left+1), bool)
    pair[ey-top, ex-left] = True
    pair[ty-top, tx-left] = True
    approach = ((a >= left) & (a <= right) & (b >= top) & (b <= bottom))
    approach &= pair[b.clip(top, bottom)-top, a.clip(left, right)-left]
    usable &= (approach | ahead).all(axis=-1)
    if not usable.any():
        return
    shade = np.sqrt(np.clip(src['color'][b, a, :3], 0., 1.))
    chroma = shade-shade.mean(axis=-1, keepdims=True)
    strength = chroma.max(axis=-1)-chroma.min(axis=-1)
    delta = np.abs(np.diff(chroma, axis=2)).sum(axis=-1)
    dist = steps-steps[first][..., None]
    accent = inside & (dist < .45*w)
    contrast = (delta.clip(0., .82)*accent[..., 1:]*accent[..., :-1]).sum(axis=-1)
    vivid = (strength*accent).sum(axis=2)/len(steps)
    face = (direction[0]*dx+direction[1]*dy)/_norm(direction)
    central = np.linalg.norm(section-centre, axis=1)/w
    score = (1.8*np.minimum(counts/len(steps), .75)+.68*face[None, :]
             -.71*central[:, None] - 1.46*steps[first]/w
             + 2.6*vivid + .31*np.minimum(contrast, 2.5))
    best = np.unravel_index(np.argmax(np.where(usable, score, -np.inf)), score.shape)
    k, m = best
    start = int(first[best])
    stop = min(start+int(counts[best])-1, start+round(.73*len(steps)))
    if stop <= start:
        return
    # Preserve the section's pigment order. Restrict UV coordinates to
    # supported samples even between adjacent crossings of the pixel grid.
    return (sx[k, m, start:stop+1], sy[k, m, start:stop+1],
            float(drive), float(np.percentile(pos, 70)))


def _joint_sweep(src, p, part, arc, sign, side, bias, root, end, width, axis, span,
                 low, high, s, d, metric, arm_rear, member, obj, free):
    """Map wrist pigment once across a taper on the hand's own curved axis.

    The strip meets the real rear silhouette. A surface seen edge on has
    less lateral room; do not flip a broad cuff from side to side as it
    passes through zero projected width. Skin always owns its leading edge.
    """
    strip = _wrist_strip(src, arc, part)
    if strip is None:
        return
    rx, ry, drive, joint = strip
    scale = arc.scale
    _, b = _local(*arc.frame, *part.stem)
    first, last = np.min(b), np.max(b)
    extent = np.max(sign*(b-side))
    sweep = drive*_flat((abs(bias)-.09)/.42)*_flat((extent/width-.28)/.54)
    if sweep < .055:
        return
    origin = np.clip(joint, root-.42*width, root+.49*width)
    # Share the main gesture's angular progress. Leave a narrow exposed
    # final point, so acceleration is still led by the small distal surface.
    length = min(.86*(end-origin), (.54+.37*sweep)*part.reach)
    if length < .34*width:
        return
    t = _sat((s-origin)/length)
    u = 1.-t
    radial = (d-axis)*sign
    edge = sign*((high if sign > 0 else low)-axis)
    inner = np.maximum(0., np.minimum(span, edge))*(1.-.20*_flat(t*3.))
    transverse = radial-inner
    # A taper at the tip, a broad bend below the cuff, and a smooth return
    # into the slower forearm. Keep one outer ink line at the common edge.
    room = min(1., extent/(1.86*width))
    breadth = width*(.62+.38*sweep)*(.64+.36*room)
    taper = (.42*u+.96*u**1.67)*(.91+.12*np.cos(2.*math.pi*(t-.38)))
    depth = breadth*taper
    outer = (depth-transverse)/np.hypot(1., depth*1.42/length)
    margin = .5*scale
    signed = np.minimum(outer, transverse+margin)
    signed = np.minimum(signed, (origin+length-s)*metric)
    signed = np.minimum(signed, (s-origin+.26*width)*metric)
    # Avoid painting a free-standing patch beside the sleeve or in front
    # of a foreshortened wrist. The limits were tested along the whole arc.
    real_arm = (d >= first) & (d <= last)
    terminal = (d >= low) & (d <= high)
    stem = (obj == part.stem_key) & member
    behind = np.where(real_arm & (stem | ~terminal),
                      _flat((arm_rear+2.4*scale)/(1.58*scale)), 1.)
    in_front = ((obj == p.key) & member) | (real_arm & ~terminal & ~stem & (arm_rear < -.98*scale))
    room_left = sign*((last if sign > 0 else first)-d)
    signed = np.minimum(signed, room_left)
    allowed = free & ~in_front & (real_arm | terminal)
    opacity = (allowed*behind*_flat(((s-origin)*metric+.27*width)/(.32*width))
               *_flat(sweep/.58))
    alpha = _sat(signed+.5)*opacity
    # Transverse texture follows the same taper as the silhouette. Lock
    # lookups to supported subpixel taps on the actual proximal cross-section.
    pitch = np.maximum(scale, breadth*.84*(.51*u+.49*np.sqrt(u)))
    along = _sat(transverse/pitch)
    band = np.rint(along*(len(rx)-1)).astype('i')
    # When the taper reaches zero its infinite centreline is still at
    # distance zero. End the hem here; the hand has its own short flick.
    rim = opacity*_sat((origin+length-s)*metric+.5)*_sat(room_left+.5)
    return alpha, outer, rim, transverse, band, rx, ry, sweep


def _roll_support(region, radius):
    # Opening keeps a broad roll joined to the cuff, excluding thin spurs.
    # The returned mask only gates the secondary roll. It cannot create a
    # new sample or truncate the pointed hand, lip or wrist stripe.
    h, w = region.shape
    footprint = [(i, j) for i in range(-radius, radius+1)
                 for j in range(-radius, radius+1) if i*i+j*j <= radius*radius]
    def window(mask, op):
        padded = np.pad(mask, radius)
        result = mask.copy()
        for i, j in footprint:
            dy, dx = i+radius, j+radius
            op(result, padded[dy:dy+h, dx:dx+w], out=result)
        return result
    return window(window(region, np.logical_and), np.logical_or)


def _exposed_hem(x, y, exposed, band, crest, hand, scale):
    """The secondary roll must share an exposed edge with the cuff.

    Grow only over actual exterior samples. Two otherwise separate lobes
    must not connect through the original sleeve, palm or an occluder.
    Leave one pixel of antialiasing around the accepted exterior.
    """
    start = exposed & (band >= .5)
    if not start.any():
        return None
    surface = start | (exposed & (crest >= .5) & (crest > hand))
    xx, yy = x-x.min()+1, y-y.min()+1
    region = np.zeros((yy.max()+2, xx.max()+2), bool)
    region[yy[start], xx[start]] = True
    todo = np.flatnonzero(surface & ~start)
    while len(todo):
        i, j = xx[todo], yy[todo]
        adjacent = np.zeros_like(i, bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                adjacent |= region[j+dy, i+dx]
        if not adjacent.any():
            break
        region[j[adjacent], i[adjacent]] = True
        todo = todo[~adjacent]
    # Only admit the existing fringe, never add new coverage.
    core = _roll_support(region, max(1, math.ceil(1.25*scale)))
    fringe = ~_inset(~core, 1)
    return fringe[yy, xx]


def draw_terminal(out, warp, priority, src, p, surface, role, look, factor, decor):
    part = _support(src, p, surface, role, look, factor)
    if part is None:
        return False
    arc = surface[0]
    # Check a one-pixel occluder even when the motion lattice is coarse.
    if arc.step > 1.:
        arc = replace(arc, step=.75)
    profile = _pressure(arc, part, look, src)
    if profile is None:
        return False
    (rows, start, limit, front, back, arm, outline, gain, donor, side, bias,
     root, end, breadth, letter, low, high) = profile
    scale = arc.scale
    clear = _limits(src, p, part, role, arc, rows, start, limit)
    grid = _screen(arc, rows, start, np.minimum(clear, limit), out.shape[:2])
    if grid is None:
        return False
    x, y, s, d = grid

    def sample(series):
        return np.interp(d, rows, series).astype('f')

    z = src['depth'][y, x]
    obj = src['obj'][y, x]
    label = src['role'][y, x]
    own = (label == role) & ((obj == p.key) | (obj == part.stem_key))
    member = (own & (np.abs(z/p.depth-1.) < .066)
              & (_dot(src['vector'][y, x, :2], p.back) > .16*_dot(p.back, p.back)))
    member |= _edge_ownership(src, p, role, x, y, (z < p.depth) & ~member)
    free = ((label != 4) & ((z >= p.depth*1.012) | member
            | ((label != role) & (z >= p.depth))) & (s < sample(clear)))
    if not free.any():
        return False
    width = part.width
    metric = arc.metric(d)
    length = max(1., end-root)
    t = _sat((s-root)/length)
    # A held narrow arc with a cupped root. Its impulse comes from the
    # measured travel; the wider outline dies away much earlier than the tip.
    fall = 4.5+look['sharpness']
    wave = np.exp(-fall*t)
    tail = 1.-t
    variation = .28+.72*wave
    span = breadth*tail*variation
    slope = -breadth*(variation+.72*wave*fall*tail)/length
    bend = -.105*width*bias
    axis = side + bend*t*(2.-t)
    cross = d-axis
    normal = np.where(s > root, np.hypot(1., (slope+np.sign(cross)*2.*bend*tail/length)/metric), 1.)
    outside = (span-np.abs(cross))/normal
    # Preserve the leading silhouette. Join only the moving roots of the
    # fan. Where individual fingers are visible their forward ends stay put.
    # A single scanline may catch the middle of an exposed finger
    # while the next catches the palm. Smooth the *join* only, leaving
    # the real leading edge and the main pressure contour unchanged.
    k = max(1, round(.108*width/arc.step))
    ahead = sample(_soft(front, k))
    outer = sample(_soft(back, k))
    rim = (s-ahead)*metric
    radius = max(1., .57*width)
    cap = np.hypot(np.minimum(s-root, 0.)*metric/radius, cross/max(.5, breadth))
    outside = np.where(s < root, (1.-cap)*min(radius, breadth), outside)
    sign = 1. if bias >= 0. else -1.
    nib = side-sign*letter
    run = max(1., .245*part.reach)
    begin = max(root, float(np.interp(nib, rows, back))-.12*width)
    v = _sat((s-begin)/run)
    mark = .207*width*abs(bias)*(1.-v)**2 - np.abs(d-nib+sign*.045*width*v)
    mark = np.minimum(mark, np.minimum((begin+run-s)*metric, (s-begin+.28*width)*metric))
    # A disabled nib contributes no distance. A finite sentinel just
    # outside the silhouette can be pulled back inside by the round join.
    contour = np.maximum(outside, mark) if letter > .4*width and abs(bias) > .46 else outside
    contour = np.minimum(contour, (end-s)*metric)
    contour = np.minimum(contour, np.minimum(d-low, high-d)+.35)
    cap_mix = _flat((rim-1.07*scale)/max(1., .115*width))
    cap_mix *= _flat(((s-root)*metric+.55*width)/(.35*width))
    cap_mix *= _flat(part.pressure*1.6)
    # Absorb the ink rim without copying the underside of a neighbouring
    # sleeve into the palm or displacing the leading half of the hand.
    cap_mix = np.maximum(cap_mix, _flat(((s-outer)*metric+2.*scale)/(1.65*scale))
                         * _flat(rim/max(scale, 1.))*_flat(part.pressure*1.6))
    arm_edge = sample(arm)
    arm_rear = (s-arm_edge)*metric
    slope = sample(np.gradient(outline, rows))
    dist = (sample(outline)-s)*metric/np.hypot(1., np.clip(metric*slope, -3., 3.))
    arm_mix = sample(gain)*_flat((arm_rear+2.45*scale)/(1.65*scale))
    arm_mix *= ((arm_rear > -.98*scale) | (member & (obj == part.stem_key)))
    arm_mix *= ~((obj == p.key) & member)
    joint = _joint_sweep(src, p, part, arc, sign, side, bias, root, end, width,
                         axis, span, low, high, s, d, metric, arm_rear,
                         member, obj, free)
    if joint is not None:
        joint_alpha, outside, opacity, across, band, rx, ry, sweep = joint
        # A forward-facing wrist can project the entire stripe back onto
        # its own sleeve. Preserve that drawing instead of repainting it.
        shift = .58*sweep*np.maximum(0., sample(outline)-arm_edge)*metric
        exterior = free & (obj != p.key) & (obj != part.stem_key)
        crest = _sat(dist-shift+.5)*arm_mix
        support = _exposed_hem(x, y, exterior, joint_alpha, crest,
                               _sat(contour+.5)*cap_mix, scale)
        if support is None:
            arm_mix = np.zeros_like(arm_mix)
            joint = None
        else:
            arm_mix *= support
    # Round the common notch while retaining both genuine silhouettes.
    blend = np.maximum(0., .36*width - np.abs(contour-dist)) / (.36*width)
    bridge = (.09*width)*blend**2*np.minimum(arm_mix, cap_mix)
    dist += bridge
    contour += bridge
    hand_alpha = _sat(contour+.5)*cap_mix*free
    sleeve_alpha = _sat(dist+.5)*arm_mix*free
    if joint is not None:
        dist = dist-shift
        sleeve_alpha = _sat(dist+.5)*arm_mix*free
        # A material boundary must never punch a transparent seam into a
        # solid silhouette. Resolve colour ownership after joining coverage.
        sleeve_alpha = np.maximum(sleeve_alpha, joint_alpha)
    alpha = np.maximum(hand_alpha, sleeve_alpha)
    selected = (alpha > .0001) & (alpha*(1.+p.power) > priority[y, x])
    if not selected.any():
        return False
    j = np.flatnonzero(selected)
    i, k = x[j], y[j]
    cx, cy, inset = part.donor
    # A continuous, bounded inverse field. The image is fetched from the
    # upstream composite, with a full bilinear margin inside one pigment.
    tx = (.75*t[j]-.32)*inset
    ty = .77*np.tanh(cross[j]/max(1., .56*breadth))*inset
    X = cx + tx*arc.u[0] + ty*arc.n[0]
    Y = cy + tx*arc.u[1] + ty*arc.n[1]
    step = np.rint((d[j]-rows[0])/arc.step).astype('i').clip(0, len(rows)-1)
    q = donor[step]
    on_stem = sleeve_alpha[j] > hand_alpha[j]
    X[on_stem] = part.stem_safe[0][q[on_stem]]
    Y[on_stem] = part.stem_safe[1][q[on_stem]]
    if joint is not None:
        wrap = joint_alpha[j] >= .5*alpha[j]
        X[wrap] = rx[band[j[wrap]]]
        Y[wrap] = ry[band[j[wrap]]]
    h, w = out.shape[:2]
    warp[k, i, 0] = (X+.5)/w
    warp[k, i, 1] = 1.-(Y+.5)/h
    warp[k, i, 2] = 1.
    warp[k, i, 3] = alpha[j]
    priority[k, i] = (1.+p.power)*alpha[j]
    if look['tint'] > 0.:
        _over(out, i, k, np.asarray(look['dye'], 'f'), look['tint']*alpha[j]*t[j]**1.3)
    if decor is None:
        return True
    pen = min(1.25, look['line']*.29)*scale
    density = _sat(look['density']*5.)
    ink = np.asarray(look['ink'], 'f')
    shade = _sat(.5+.5*pen-np.abs(contour-.2*pen))*cap_mix
    hem = _sat(.5+.5*pen-np.abs(dist-.2*pen))*arm_mix
    if joint is not None:
        fall = _sat(.5+.5*pen-np.abs(outside-.2*pen))*opacity*_sat(across+.5)
        hem = np.maximum(hem*(1.-joint_alpha), fall*(1.-_sat(dist+.5)*arm_mix))
    # There is one outer line. Suppress the seam where the two fills meet.
    ring = np.maximum(shade*(1.-sleeve_alpha), hem*(1.-hand_alpha))
    _over(decor, x, y, ink, .68*free*ring*density*_sat(pen))
    energy = (_stable(p.key ^ look['seed'])-.5)*look['scatter']
    flick = max(.1, (.139+.077*energy)*part.reach)
    q = _sat((s-end+.23*flick)/(1.23*flick))
    taper = (4.*q*(1.-q))**look['sharpness']*(1.-.72*q)
    pen = scale*look['line']*(.41+.17*energy)*taper
    opacity = free*_sat(look['density']*3.1)*_sat(pen)*_sat(part.pressure*1.5)
    offset = np.abs(d-side-bend)
    _over(decor, x, y, ink, opacity*_sat(.5+.5*pen-offset))
    if look['accent']:
        glow = _sat(.5+.19*pen-np.abs(offset-1.29*scale))
        _over(decor, x, y, np.asarray(look['edge'], 'f'), opacity*glow*look['accent']*.73)
    return True

# SPDX-License-Identifier: GPL-3.0-or-later
"""Swept calligraphy on visible motion patches. No pose data or scene mutation.

All screen lengths use pixels at the actual output size. XY points to the previous
sample, ZW to the next. A patch owns a centreline, a transverse footprint and
one coherent fill colour, even if its rear outline has several small gaps.
"""
import math
from dataclasses import dataclass

import numpy as np


def _norm(v):
    return np.hypot(v[..., 0], v[..., 1])


def _dir(v):
    return v / np.maximum(_norm(v)[..., None], 1.e-6)


def _perp(v):
    return np.stack((-v[..., 1], v[..., 0]), axis=-1)


def _dot(a, b):
    return (a * b).sum(axis=-1)


def _sat(x):
    return np.clip(x, 0., 1.)


def _flat(x):
    x = _sat(x)
    return x * x * (3. - 2. * x)


def _stable(key):
    # The object key is the Cryptomatte bit pattern. Never seed by frame or tile.
    x = int(key) & 0xffffffff
    x = ((x ^ (x >> 16)) * 0x7feb352d) & 0xffffffff
    x = ((x ^ (x >> 15)) * 0x846ca68b) & 0xffffffff
    return (x ^ (x >> 16)) / 4294967296.


@dataclass
class Patch:
    key: int
    centre: np.ndarray
    back: np.ndarray
    forward: np.ndarray
    depth: float
    span: float
    colour: np.ndarray
    power: float
    follow: float
    mass: float


def _mode_colour(rgba, weights):
    # Work in approximate display space. Select the dominant observed flat,
    # preserving pigment on a thin object even next to a high-contrast outline.
    c = np.sqrt(np.clip(rgba[:, :3] / np.maximum(rgba[:, 3:], .08), 0., 8.))
    lo = np.percentile(c.mean(axis=1), 16)
    w = weights * np.where(c.mean(axis=1) < .6 * lo, .1, 1.)
    mid = np.average(c, axis=0, weights=w)
    for radius in (.31, .17, .115):
        dist = np.sum((c-mid)**2, axis=1)
        u = w * np.maximum(0., 1. - dist/(radius*radius))**2
        if float(u.sum()) < .03*float(w.sum()):
            mid = c[np.argmin(dist/np.maximum(w, .12))]
        else:
            mid = np.average(c, axis=0, weights=u)
    return (mid*mid).astype('f')


def _patches(frame, role, look, factor, after):
    h, w = frame['role'].shape
    scale = h / 540.
    gate = max(.35, look['threshold'] * scale/factor)
    # Sample broad surfaces as well as silhouettes. A turning face or arm
    # can have slow contours and fast interior motion.
    step = max(1, round(scale * 1.45))
    grid = (slice(step//2, None, step),)*2
    flow = frame['vector'][grid]
    speed = _norm(flow[..., :2])
    valid = ((frame['role'][grid] == role) & (speed > gate) &
             (frame['coverage'][grid] > .61))
    y, x = np.where(valid)
    minimum = max(3, int(16*scale**2/step**2))
    if len(x) < minimum:
        return []
    mag = speed[y, x]
    y, x = y*step + step//2, x*step + step//2
    ids = frame['obj'][y, x]
    pt = np.stack((x, y), axis=-1).astype('f')
    v = frame['vector'][y, x]
    z = frame['depth'][y, x]
    raw = frame['color'][y, x]
    # Bins only nominate a point with good interior support. The stroke is
    # fitted in continuous image coordinates and does not snap to this grid.
    cell = max(3, round(14*scale))
    tile = (y//cell)*(w//cell+1) + x//cell
    bins = (ids.astype(np.uint64) << np.uint64(32)) | tile.astype(np.uint64)
    keys, which, counts = np.unique(bins, return_inverse=True, return_counts=True)
    scores = np.bincount(which, weights=mag)/counts
    scores *= np.minimum(1., counts/(.39*(cell/step)**2))**.42
    order = np.lexsort((-mag, which))
    start = np.cumsum(counts)-counts
    seeds = order[start+counts//2]
    left = np.ones(len(seeds), dtype=bool)
    radius = 56.*scale
    result = []
    # The same material can occur on both fast and supporting limbs. Restrict
    # the angular, depth, position and motion neighbourhood before fitting.
    for j in np.argsort(-scores, kind='stable'):
        if not left[j]:
            continue
        c = seeds[j]
        obj = ids[c]
        pivot = pt[c]
        heading = v[c,:2]
        peak = float(mag[c])
        delta = pt - pivot
        connected = ((ids == obj) & (_dot(delta, delta) < (1.74*radius)**2) &
                     (np.abs(z-z[c]) < max(.002, float(z[c])*.085)) &
                     (mag >= .39*peak) & (mag < 2.4*peak+1.) &
                     (_dot(v[:, :2], heading) > .735*mag*peak))
        ix = np.flatnonzero(connected)
        local = pt[ix]
        if len(ix) >= minimum:
            center = pivot
            for _ in range(3):
                q = local-center
                u = np.maximum(0., 1.-_dot(q,q)/(radius*radius))
                weights = u*u*(mag[ix]/peak)**1.65
                if float(weights.sum()) < .01:
                    break
                center = np.average(local, axis=0, weights=weights)
            near = _norm(local-center) < radius
            ix = ix[near]
        else:
            center = pivot
        # A single coherent gesture gets a single ribbon, not one per finger.
        nearby = _norm(pt[seeds]-center) < radius*1.69
        allied = _dot(v[seeds,:2],heading) > .50*mag[seeds]*peak
        left[nearby & allied & (ids[seeds] == obj)] = False
        left[j] = False
        if len(ix) < minimum:
            continue
        q = pt[ix]
        weights = (.30+.70*_sat(1.-(_norm(q-center)/radius)**2))*(mag[ix]/peak)**1.36
        avg = np.average(v[ix], axis=0, weights=weights).astype('f')
        back, forward = avg[:2], avg[2:]
        speed0 = float(_norm(back))
        if speed0 <= gate:
            continue
        tangent = _dir(back)
        normal = _perp(tangent)
        middle = np.average(q, axis=0, weights=weights)
        lateral = _dot(q-middle, normal)
        lo, hi = np.percentile(lateral, (6,94))
        span = max(1., float(hi-lo))
        if span < 2.5*scale:
            continue
        # Root in the rear half. The current silhouette will be composited
        # above this interior anchor, so the band meets an actual edge.
        along = _dot(q-middle, tangent)
        anchor = (middle + normal*(lo+hi)*.29 +
                  tangent*min(float(np.percentile(along, 72)), span*.25))
        energy = float(_sat((speed0*factor/scale-look['threshold'])/look['ramp'])**look['curve'])
        # Loosen the stroke as a limb decelerates, release it on a hard reversal.
        follow = float(_sat((_dot(-forward,tangent)/speed0+.15)/.92))
        if after and _norm(forward) > gate:
            continue
        mass = float(len(ix)*step**2/scale**2)
        strength = energy*min(1., math.sqrt(mass/160.))*(.42+.58*follow)
        if strength < .021:
            continue
        colour = _mode_colour(raw[ix], weights)
        depth = float(np.median(z[ix]))
        result.append(Patch(int(obj), anchor.astype('f'), back, forward, depth,
                            span, colour, strength, follow, mass))
    # Thin attached accents and pieces of an outfit may have their own
    # object IDs. Reject redundant strokes at nearly coincident anchors.
    kept = []
    for p in sorted(result, key=lambda p: p.power*math.sqrt(min(1700., p.mass)), reverse=True):
        if any(_norm(p.centre - b.centre) < min(.65*radius, .54*(b.span+p.span))
               and _dot(_dir(p.back),_dir(b.back)) > .73
               and abs(p.depth-b.depth) < .04*max(.001,p.depth) for b in kept):
            continue
        kept.append(p)
    return kept


def _previous(frame, p, centre, incoming, scale, role):
    # Follow the same moving surface in the earlier exposure. An occluder,
    # a different motion direction or an inconsistent return cuts the path.
    h, w = frame['role'].shape
    r = int(math.ceil(max(3*scale, min(p.span*.34, 17*scale))))
    x, y = np.rint(centre).astype(int)
    if not (-r < x < w+r and -r < y < h+r):
        return None
    roi = np.s_[max(0,y-r):min(h,y+r+1), max(0,x-r):min(w,x+r+1)]
    field = frame['vector'][roi]
    ok = ((frame['obj'][roi] == p.key) & (frame['role'][roi] == role) &
          (frame['coverage'][roi] > .54))
    speed = float(_norm(incoming))
    miss = _norm(field[...,2:]+incoming)
    ok &= miss < max(4*scale, speed*.36)
    if not ok.any():
        return None
    back = np.median(field[ok,:2], axis=0)
    length = float(_norm(back))
    if (length < max(.8*scale, .10*speed) or length > 2.6*speed or
            _dot(_dir(back),_dir(incoming)) < .16):
        return None
    return back


def _centreline(p, history, extent, scale, role):
    # Tangents interpolate observed screen displacements on both sides of
    # the current pose. The last knot is bounded by the last valid sample.
    points = [p.centre, p.centre+p.back]
    v = p.back
    for prev in history[1:math.ceil(extent)]:
        v = _previous(prev, p, points[-1], v, scale, role)
        if v is None:
            break
        points.append(points[-1]+v)
    knots = np.stack(points)
    spans = np.diff(knots, axis=0)
    dirs = _dir(spans)
    outgoing = p.forward
    first = _dir(p.back - outgoing) if _dot(outgoing,p.back) < 0 else dirs[0]
    tangents = np.vstack((first, _dir(dirs[1:]+dirs[:-1]), dirs[-1]))
    curve = [knots[:1]]
    for i, (a, b) in enumerate(zip(knots[:-1],knots[1:])):
        dt = min(1., extent-i)
        if dt <= 0.:
            break
        size = float(_norm(b-a))
        n = max(3, min(40, math.ceil(size*dt/(8.*scale))))
        u = np.linspace(0.,dt,n+1, dtype='f')[1:,None]
        h = (1.-u)*tangents[i]-u*tangents[i+1]
        curve.append(a+(u*u*(3.-2.*u))*(b-a)+size*u*(1.-u)*h)
    return np.concatenate(curve,axis=0)
def _coordinates(curve, pad, h, w):
    """Continuous distance along / across a tapered stroke in a bounded strip.

    Each pair of adjacent normal planes shares its boundary with the next.
    This avoids a new square-ended cap at every velocity sample.
    """
    steps = np.diff(curve,axis=0)
    d = _norm(steps)
    run = float(d.sum())
    if run < 1. or float(d.min()) < .00001:
        return None
    tang = _dir(steps)
    cross = _perp(_dir(np.vstack((tang[0],tang[:-1]+tang[1:],tang[-1]))))
    facing = -_perp(cross)
    fences = np.stack((curve-pad*cross,curve+pad*cross),axis=1)
    low = np.floor(fences.min(axis=1)-1.).astype(int)
    high = np.ceil(fences.max(axis=1)+2.).astype(int)
    x0,y0 = np.maximum((0,0),low.min(axis=0))
    x1,y1 = np.minimum((w,h),high.max(axis=0))
    if x1<=x0 or y1<=y0:
        return None
    distance = np.full((y1-y0,x1-x0),np.inf,'f')
    along = np.zeros_like(distance)
    start = 0.
    for i,ds in enumerate(d):
        a,b = curve[i],curve[i+1]
        x,y = np.maximum((x0,y0),np.minimum(low[i],low[i+1]))
        X,Y = np.minimum((x1,y1),np.maximum(high[i],high[i+1]))
        if x<X and y<Y:
            px = np.arange(x,X,dtype='f')[None,:]-a[0]
            py = np.arange(y,Y,dtype='f')[:,None]-a[1]
            u = px*facing[i,0]+py*facing[i,1]
            v = (b[0]-a[0]-px)*facing[i+1,0]+(b[1]-a[1]-py)*facing[i+1,1]
            valid = (u>=-.0001)&(v>=-.0001)
            f = _sat(u/np.maximum(u+v,.0001))
            left = px*cross[i,0]+py*cross[i,1]
            right = (px-steps[i,0])*cross[i+1,0]+(py-steps[i,1])*cross[i+1,1]
            across = left+f*(right-left)
            roi = np.s_[y-y0:Y-y0,x-x0:X-x0]
            view = distance[roi]
            valid &= np.abs(across)<np.abs(view)
            view[valid] = across[valid]
            along[roi][valid] = (start+f[valid]*ds)/run
        start += ds
    yy,xx = np.where(np.abs(distance)<pad)
    if not len(xx):
        return None
    curvature = float(_dot(cross[0],facing[-1]))
    return yy+y0, xx+x0, along[yy,xx], distance[yy,xx], curvature, run


def _ribbon(out, frame, p, curve, look, scale, role, age):
    h,w = frame['role'].shape
    size = float(_norm(np.diff(curve,axis=0)).sum())
    brush = look['brush']
    seed = int(p.key) ^ (int(look['seed'])*0x39231)
    scatter = look['scatter']
    # The projected silhouette sets an upper bound on the width of a brush.
    radius = look['width']*scale*(1.82 if brush=='SAKUGA' else 1.47)
    width = min(radius*(.57+.43*p.power), p.span*1.08, size*.49)
    line = look['line'] * scale * (.53+.47*p.power)
    density = look['density']
    accent = look['accent']
    if size < 3.*scale or (not look['fill'] and not (line and density)):
        return 0
    support = max(width, min(p.span*.83, 45*scale, size*.32))
    bounds = _coordinates(curve, max(support*1.24, width)+line*3.+scale*3., h,w)
    if bounds is None:
        return 0
    y, x, q, across, bend, run = bounds
    labels = frame['role'][y,x]
    distance = frame['depth'][y,x]
    # Keep the current silhouette and facial partition intact. Within the
    # character only paint a receding, distinct surface behind the gesture.
    same = frame['obj'][y,x] == p.key
    self_mask = labels == role
    depth = _flat((distance/p.depth-.996)*190.)
    revealed = _flat((distance/p.depth-1.018)*27.)
    depth *= np.where(self_mask, np.where(same,0.,.59*revealed), 1.)
    depth[labels==4] = 0.
    front = frame['vector'][y,x,:2]
    coflow = _norm(front-p.back)<float(_norm(p.back))*.46
    depth[self_mask & coflow] = 0.
    if age and look['stop']=='SHRINK':
        # Shorten only the visible part. Shrinking the hidden overlap too
        # ends an effect prematurely on a broad limb.
        emerging = depth > .08
        if not emerging.any():
            return 0
        root = float(q[emerging].min())
        q = _sat(root+(q-root)/max(.001,1.-age))
    # The pigment and rim share one footprint. Save a quiet margin for the
    # point of the stroke before splitting it into small secondary accents.
    sign = (-1. if bend>0 else 1.) if abs(bend)>.055 else (1. if _stable(seed)>.5 else -1.)
    t = across*sign
    ink = np.asarray(look['ink'],'f')
    edge = np.asarray(look['edge'],'f')
    dye = np.asarray(look['dye'],'f')
    # Pigment interpolation in display-like space keeps dark cloth from
    # turning into a bright block of the preset tint.
    base = ((1.-look['tint'])*np.sqrt(p.colour)+look['tint']*np.sqrt(dye))**2
    mark = np.zeros((len(q),4),'f')
    sharpness = float(look['sharpness'])
    taper = (.51+.64*sharpness)
    pressure = np.maximum(0.,1.-q**1.30)**taper
    colour_decay = 1.-q**3
    def between(a,b):
        return _sat(np.minimum(t-a, b-t)+.5)*_sat(b-a)
    def glaze(colour,opacity):
        a = _sat(opacity)[:,None]
        mark[:,:3] += (colour-mark[:,:3])*a
        mark[:,3:] += (1.-mark[:,3:])*a
    def trail(centre,thick,start,end,colour,strength):
        if thick<=0 or strength<=0 or end<=start:
            return
        f = _sat((q-start)/(end-start))
        k = (4.*f*(1.-f))**(.38+.23*sharpness)
        half = .5*thick*k
        glaze(colour, between(centre-half,centre+half)*strength*(1.-f**4))
    rnd = _stable(seed+0xa8543)
    delta = (rnd-.5)*scatter
    fill = float(look['fill'])
    if brush=='SAKUGA':
        # One convex outer arc and a shorter cut on the concave side.
        crown = width*(.48-.23*q+.045*np.sin(np.pi*q))
        belly = crown-width*pressure*(.80+.10*q)
        taper2 = _sat(1.-q/(.66+.22*delta))
        if fill:
            glaze(base, between(belly,crown)*fill*colour_decay)
            inset = belly-width*(.033+.18*q)
            glaze(base, between(inset-width*.20*taper2**taper,inset)*fill*.90*taper2**.31)
        if density and line:
            emphasis = min(1.,density/.35)
            trail(crown, line*.82, .025, 1., ink, .89*emphasis)
            trail(crown-.16*width*pressure, line*1.13, .04,.82,edge,accent*emphasis)
            trail(belly, line*.46, .085, .74+.17*delta, ink, .69*emphasis)
            # Satellite lines live on the same arc and stop before its tip.
            for i in range(min(9,math.floor(3.*density))):
                m = _stable(seed+71*i+9)
                offset = (i+1.)*(line*1.48+.09*width)*(1.-.41*q)
                trail(crown+offset,line*(.54-.18*m),.08+.055*i,.72+.22*(m-.5)*scatter,
                      ink,(.49+.18*m)*emphasis)
    elif brush=='MANGA':
        if fill:
            glaze(base, between(-.45*width*pressure,.45*width*pressure)*fill*colour_decay)
        if density and line:
            num = max(1,min(25,round((3.+support/(6.*scale))*density)))
            for i in range(num):
                m = _stable(seed+101*i)
                offset = ((i+.5+(m-.5)*scatter*.26)/num-.5)*support
                center = offset*(1.-.19*q)+.16*support*(q*q)
                begin = .018+scatter*.25*_stable(seed+139*i+33)
                end = 1.-scatter*.43*m
                pen = line*(.40+.59*_stable(seed+79*i))*(1. if i%3==0 else .64)
                trail(center,pen*2.24,begin-.01,end,edge,accent)
                trail(center,pen,begin,end,ink,1.)
                if i%3==0:
                    trail(center-1.64*pen,pen*.37,begin+.12,end*.92,ink,.86)
    elif brush=='NEON':
        if fill:
            glaze(base,between(-.47*width*pressure,.47*width*pressure)*fill*colour_decay)
        if density and line:
            n = max(1,min(20,round((2.+support/(8.*scale))*density)))
            for i in range(n):
                m = _stable(seed+37*i)
                off = ((i+.5)/n-.5)*support*(1.-.38*q)
                start = .022+.13*m*scatter
                end = 1.-scatter*.4*_stable(seed+i+41)
                pen = line*(.44+.82*m)
                trail(off,pen*2.6,start-.01,end,dye,accent*.73)
                trail(off,pen,start,end,ink,.98)
                trail(off+pen*1.36,pen*.5,start+.1,end*.88,edge,accent)
    else:
        if fill:
            glaze(base,between(-.46*width*pressure,.49*width*pressure)*fill*colour_decay)
        if density and line:
            n = max(1,min(12,round(density*3.7)))
            for i in range(n):
                m = _stable(seed+53*i)
                edge_y = (.46*width+(i//2)*line*2.1)*(1. if i%2==0 else -1.)
                center = edge_y*(.38+.62*pressure)
                end = 1.-m*scatter*.31
                trail(center,line*(.94-.37*m),.018+.08*m,end,ink,.85*min(1.,density*3.))
                trail(center-line*1.5,line*.65,.068+.12*m,end*.8,edge,accent)
    power = look['strength'] * p.power * (1.-age)
    visibility = depth * _flat(q*run/max(2.*scale,width*.24))
    if age and look['stop']=='BREAK':
        cell = np.floor((q*run+scatter*t)/max(2.,scale*5.)).astype('i')
        visibility *= np.mod(np.sin(cell*9.734+seed%721)*514.1,1.)>=age
    alpha = _sat(mark[:,3]*visibility*power)
    active = alpha>.0004
    if not active.any():
        return 0
    x,y = x[active],y[active]
    a = alpha[active,None]
    previous = out[y,x]
    previous[:,:3] = previous[:,:3]*(1.-a) + mark[active,:3]*(a/mark[active,3:])
    previous[:,3:] = previous[:,3:]*(1.-a)+a
    out[y,x] = previous
    return 1


def gestures(out, current, history, role, look, factor, age, since=()):
    scale = current['role'].shape[0]/540.
    patches = _patches(history[0], role, look, factor, bool(age))
    if not patches:
        return 0
    total = 0
    for p in sorted(patches, key=lambda p: -p.depth):
        if not math.isfinite(p.depth) or p.depth <= 0.:
            continue
        if age:
            h, w = current['role'].shape
            x,y = np.rint(p.centre).astype(int)
            threshold = max(.35,look['threshold']*scale/factor)
            if (not (0<=x<w and 0<=y<h) or
                    any(sample['obj'][y,x]!=p.key or sample['role'][y,x]!=role or
                        _norm(sample['vector'][y,x,:2])>threshold for sample in since)):
                continue
        amount = (.45+.41*p.power)*(.55+.45*p.follow)
        extent = look['length']*amount*(1.+.18*look['scatter']*(_stable(p.key+look['seed'])-.5))
        curve = _centreline(p, history, extent, scale, role)
        total += _ribbon(out, current, p, curve, look, scale, role, age)
    return total

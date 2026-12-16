# SPDX-License-Identifier: GPL-3.0-or-later
"""Extend the exterior of an observed 2D colour surface in the direction of motion.

Only supported, visible spans may supply paint. Their empty neighbours bound a
directed dilation. An inverse UV is recorded only for the new colour and the
rim it absorbs. No projected image of another frame, skeleton, or 3D mesh is
created. RGB still comes from the user's own upstream compositor effects.
"""
import math
from dataclasses import dataclass

import numpy as np

from .motion_gestures import _dir, _dot, _flat, _norm, _patches, _perp, _sat, _stable


def enabled(settings):
    look = settings['CHARACTER']
    return bool(look['enabled'] and look['strength'] and look.get('stretch', 0.)
                and look['fill'] and look['brush']=='SAKUGA')


def _box(v, r, axis=0):
    if r < 1:
        return v
    x = np.moveaxis(v, axis, 0)
    n = len(x)
    pad = [(r+1,r)]+[(0,0)]*(x.ndim-1)
    sums = np.cumsum(np.pad(x,pad,mode='edge'),axis=0,dtype=np.float64)
    ans = ((sums[2*r+1:]-sums[:n])/(2*r+1)).astype('f')
    return np.moveaxis(ans,0,axis)


def _soft(v, r, axis=0):
    return _box(_box(v,r,axis),r,axis)


def _basis(p, scale):
    """Circular interpolation through the current, earlier and later sample.
    Use a straight tangent for translation and limit curvature near a pivot.
    """
    before = float(_norm(p.back))
    after = float(_norm(p.forward))
    direction = _dir(p.back)
    normal = _perp(direction)
    if after < 1.5*scale or _dot(p.forward,p.back)>=0.:
        return direction, normal, 20000.*scale
    sine = float(_dot(normal,p.forward)/after)
    if sine < 0:
        sine = -sine
        normal = -normal
    # Circumradius = opposite chord / (2 sin included angle).
    radius = max(124.*scale, 1.04*before, .5*float(_norm(p.forward-p.back))/max(sine,.001))
    radius = min(radius,20000.*scale)
    s = min(.65, .5*before/radius)
    c = math.sqrt(1.-s*s)
    return direction*c-normal*s, normal*c+direction*s, radius


def _project(origin, u, n, radius, s, depth):
    a = s/radius
    x = (radius-depth)*np.sin(a)
    y = depth+(radius-depth)*(2.*np.sin(.5*a)**2)
    return origin[0]+x*u[0]+y*n[0], origin[1]+x*u[1]+y*n[1]


def _local(origin, u, n, radius, x, y):
    a,b = x-origin[0],y-origin[1]
    X = a*u[0]+b*u[1]
    Y = a*n[0]+b*n[1]
    d = (2.*radius*Y-Y*Y-X*X)/(radius+np.hypot(X,radius-Y))
    return np.arctan2(X,radius-Y)*radius, d



@dataclass
class _Arc:
    origin: np.ndarray
    u: np.ndarray
    n: np.ndarray
    radius: float
    step: float
    scale: float
    s: np.ndarray
    d: np.ndarray

    @property
    def frame(self):
        return self.origin,self.u,self.n,self.radius

    def metric(self, d):
        return (self.radius-d)/self.radius


def _connected(mask, anchor, s, d, pad):
    """Run connectivity with a small allowance for a seam between two meshes.

    Keep every finger interval. Connectivity is only used for surface selection.
    A gap between the intervals remains a gap in the artwork.
    """
    j, transitions = np.where(np.diff(np.pad(mask,((0,0),(1,1)))))
    row=j[::2]
    a,b=transitions[::2],transitions[1::2]-1
    if not len(row):
        return
    rank=np.where(anchor, s[None,:]**2+d[:,None]**2, np.inf)
    rid,cid=np.unravel_index(np.argmin(rank), mask.shape)
    hit=np.flatnonzero((row==rid)&(a<=cid)&(b>=cid))
    if not len(hit) or not np.isfinite(rank[rid,cid]):
        return
    parent=list(range(len(row)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    def link(i,j):
        parent[find(i)] = find(j)
    before=[]
    layer=[]
    last=-2
    for i,(y,x0,x1) in enumerate(zip(row.tolist(),a.tolist(),b.tolist())):
        if y!=last:
            before=layer if y==last+1 else []
            layer=[]
            last=y
        if layer and x0-layer[-1][2]<=pad:
            link(i,layer[-1][0])
        for k,l,r in before:
            if l>x1+pad:
                break
            if r>=x0-pad:
                link(i,k)
        layer.append((i,x0,x1))
    owner=find(int(hit[0]))
    keep=np.asarray([find(i)==owner for i in range(len(row))])
    rows,lo,hi = row[keep],a[keep],b[keep]
    if not len(rows):
        return
    return rows,lo,hi


def _surface(src,p,scale,role,threshold):
    """Unroll just the visible component around a velocity maximum."""
    h,w=src['role'].shape
    u,n,radius=_basis(p,scale)
    step=max(.63,scale*.48)
    rows=np.arange(-141.*scale,min(.71*radius,182.*scale),step,dtype='f')
    axis=np.arange(-163.*scale,163.*scale,step,dtype='f')
    arc=_Arc(p.centre,u,n,radius,step,scale,axis,rows)
    x,y=_project(*arc.frame,axis[None,:],rows[:,None])
    inside=(x>=0)&(x<w)&(y>=0)&(y<h)
    X=np.rint(x).astype('i').clip(0,w-1)
    Y=np.rint(y).astype('i').clip(0,h-1)
    label=src['role'][Y,X]
    z=src['depth'][Y,X]
    obj=src['obj'][Y,X]
    vec=src['vector'][Y,X]
    speed=_norm(vec[...,:2])
    basis=np.cos(axis[:,None]/radius)*u+np.sin(axis[:,None]/radius)*n
    toward=_dot(vec[...,:2],basis)
    following=-_dot(vec[...,2:],basis)
    local_rate=arc.metric(rows)[:,None]
    key=obj==p.key
    depth=np.abs(z/p.depth-1.)
    peak=float(_norm(p.back))
    usable=(inside & (label==role) & (src['coverage'][Y,X]>.32)
            & (depth<np.where(key,.11,.062)) & (toward>.62*speed)
            & (speed>max(.3,.72*threshold)) & (speed>.32*peak*np.sqrt(local_rate)))
    # A noisy coverage hole one sample wide should not split the arm at the cuff.
    between=usable[:,2:]&usable[:,:-2]&(label[:,1:-1]==role)&(depth[:,1:-1]<.08)
    usable[:,1:-1]|=between
    if not (usable&key).any():
        return
    runs=_connected(usable,usable&key,axis,rows,max(2,round(1.55*scale/step)))
    if runs is None:
        return
    y,left,right=runs
    chosen=np.zeros_like(usable,dtype='i')
    chosen[y,left]=1
    good=right+1<len(axis)
    chosen[y[good],right[good]+1]=-1
    chosen=np.cumsum(chosen,axis=1)>0
    # The next constituent span, untracked joint or near object stops growth.
    # Limits are evaluated along the whole path, not only at its last point.
    obstacles=((label==4)|(z<.975*p.depth)|((label==role)&(z<p.depth*1.02)))&~chosen
    block=obstacles|chosen
    indices=np.arange(len(axis),dtype='i')
    ahead=np.minimum.accumulate(np.where(block,indices,len(axis))[:,::-1],axis=1)[:,::-1]
    behind=np.maximum.accumulate(np.where(block,indices,-1),axis=1)
    previous=behind[y,(left-1).clip(0)]
    upcoming=ahead[y,(right+1).clip(None,len(axis)-1)]
    return arc, runs, previous, upcoming, toward, following, X[chosen],Y[chosen]


def _paths(y,edge,tolerance):
    """Trace neighbouring outer edges, splitting at a fork or disocclusion."""
    heads={}
    paths=[]
    last=-2
    current={}
    for i,(j,q) in enumerate(zip(y.tolist(),edge.tolist())):
        if j!=last:
            heads=current if j==last+1 else {}
            current={}
            last=j
        best=min(heads,key=lambda x:abs(x-q)) if heads else None
        if best is not None and abs(best-q)<=tolerance:
            path=heads.pop(best)
        else:
            path=[]
            paths.append(path)
        path.append(i)
        current[q]=path
    return paths


def _ceiling(x,step):
    """Largest admissible extension that can approach each obstruction smoothly."""
    d=np.arange(len(x),dtype='f')*step
    left=np.minimum.accumulate(x-d)+d
    right=np.minimum.accumulate((x+d)[::-1])[::-1]-d
    return np.maximum(0.,np.minimum(left,right))


@dataclass
class _Tip:
    start: float
    root: np.ndarray
    width: np.ndarray
    reach: np.ndarray
    clearance: np.ndarray
    energy: np.ndarray
    sign: int

def _outer_runs(surface,src):
    """Join an isolated subpixel rim back to the same visible body.

    A real opening (including a small space between fingers) stays open.
    An intervening foreground pixel or a protected pixel is never bridged.
    """
    arc,(row,left,right),previous,upcoming,_,_,_,_=surface
    if len(row)<2 or src is None:
        return row,left,right,previous,upcoming
    metric=arc.metric(arc.d[row])
    width=(right-left+1)*arc.step*metric
    gap=left[1:]-right[:-1]-1
    neighbours=((row[1:]==row[:-1]) & (gap>=1) &
                (gap*arc.step*metric[1:]<=1.08*arc.scale) &
                (np.minimum(width[:-1],width[1:])<1.22*arc.scale))
    i=np.flatnonzero(neighbours)
    if not i.size:
        return row,left,right,previous,upcoming
    def sample(indices,at):
        x,y=_project(*arc.frame,arc.s[at],arc.d[row[indices]])
        h,w=src['role'].shape
        x=np.rint(x).astype('i').clip(0,w-1)
        y=np.rint(y).astype('i').clip(0,h-1)
        return src['obj'][y,x],src['role'][y,x],src['depth'][y,x]
    a,ra,za=sample(i,right[i])
    b,rb,zb=sample(i+1,left[i+1])
    allow=(a==b)&(ra==rb)&(ra!=4)&(np.abs(za-zb)<.04*za)
    for shift in range(1,int(gap[i].max())+1):
        obj,role,z=sample(i,np.minimum(right[i]+shift,left[i+1]))
        allow&=(role!=4)&((obj==a)|(z>1.01*np.maximum(za,zb)))
    join=np.zeros(len(row)-1,bool)
    join[i[allow]]=True
    first=np.r_[True,~join]
    last=np.r_[~join,True]
    return row[first],left[first],right[last],previous[first],upcoming[last]


def _stroke_field(arc,row,thickness,travel,energy,room,material,look,amount):
    """One distribution across the moving section, not one peak per edge.

    Order the visible back by distance across the path. The moving area
    determines the centre of the principal stroke. A well-supported shoulder
    of that stroke may carry one thinner accent. A skin/cloth seam receives
    its own width and speed, irrespective of the number of coloured stripes.
    """
    step,unit=arc.step,arc.scale
    wide=look['width']*unit
    chosen=np.flatnonzero(np.r_[row[1:]!=row[:-1],True])
    span_rows=row[chosen]
    objects=material[chosen]
    result=np.zeros_like(energy)
    support=np.zeros_like(energy)
    radius=max(1,int(round(3.2*unit/step)))
    # A short change of object id at the edge is not enough to split a
    # gesture. Keep a continuous interval only when its two neighbours agree.
    cuts=np.flatnonzero(np.r_[True,(np.diff(span_rows)!=1)|(objects[1:]!=objects[:-1]),True])
    for a,b in zip(cuts[:-1],cuts[1:]):
        if (b-a)*step<3.*unit and a>0 and b<len(objects) and objects[a-1]==objects[b]:
            objects[a:b]=objects[b]
    cuts=np.flatnonzero(np.r_[True,(np.diff(span_rows)!=1)|(objects[1:]!=objects[:-1]),True])
    for a,b in zip(cuts[:-1],cuts[1:]):
        ids=chosen[a:b]
        span=(len(ids)-1)*step
        if span<5.*unit:
            continue
        x=np.arange(len(ids),dtype='f')*step
        stock=_soft(thickness[ids],radius)
        move=_soft(travel[ids],radius)
        weight=_soft(energy[ids],radius)
        if float(weight.max())<.045:
            continue
        # Work in physical pixels. The near and far sides of an arc have
        # different distances for the same angle.
        clear=_flat((room[ids]-1.35*unit)/max(4.*unit,.62*wide))
        window=_soft(clear,radius)
        edge=np.minimum(x,span-x)
        seat=_flat(edge/min(span*.24,max(3.*unit,.32*wide)))
        thick=_flat((stock-1.5*unit)/max(3.*unit,wide*.72))
        power=weight*move
        budget=power*window*seat
        mass=budget*(.15+.85*thick)*np.sqrt(np.minimum(stock,wide*2.))
        total=float(mass.sum())
        if total<.01:
            continue
        # Orient the stroke toward the faster end. Use the moment of the
        # whole exposed section so tiny local speed peaks cannot move it.
        avg=float(np.dot(x,mass)/total)
        bias=float(np.dot(x-span*.5,budget)/max(.01,float(budget.sum())))
        sign=1. if bias<=0. else -1.
        leverage=_sat(abs(bias)/(span*.18))
        centre=float(np.clip(avg-sign*span*(.036+.075*leverage),.16*span,.84*span))
        pen=min(span*.37,max(3.2*unit,wide*.84))
        # End at a bend if the rear silhouette runs along the path. Do not
        # draw a new hook simply because a very narrow interval was exposed.
        reach=look['length']*move
        body=np.minimum(.056*reach,stock*.29)*(.38+.62*thick)
        length=np.minimum(np.minimum(reach*.216,wide*3.3),span*.89)
        pressure=body*seat
        def lobe(pos,half,amp,asymmetry):
            distance=(x-pos)*sign
            side=np.where(distance<0.,1.-asymmetry,1.+asymmetry)
            t=_sat(np.abs(distance)/(side*half))
            return amp*(1.-t**1.34)**(1.23+.62*look['sharpness'])
        primary=length*(.22+.78*float(np.interp(centre,x,thick)))
        pressure=np.maximum(pressure,lobe(centre,pen,primary,.32))
        # A long exposed margin can support a fine line of colour leaving
        # its side. Do not seed a peak at every endpoint or every material.
        offset=(centre-x)*sign
        quality=window*seat*_flat((offset-pen*.78)/max(2.*unit,pen*.58))
        quality*=weight*_flat((stock-1.5*unit)/(4.*unit))
        quality*=_flat((span*.52-offset)/max(3.*unit,span*.18))
        if quality.size and float(quality.max())>.28:
            j=int(np.argmax(quality))
            half=min(pen*.45,max(3.*unit,stock[j]*.86))
            accent=np.minimum(reach*.116,half*5.25)*(.5+.5*quality[j])
            pressure=np.maximum(pressure,lobe(x[j],half,accent,.22))
        # A final physical support limit and the actual free interval take
        # precedence over the shape function, also at a change of direction.
        envelope=pressure*amount*weight*seat*clear
        result[ids]=np.minimum(room[ids],envelope)
        support[ids]=weight
    return result,support


def _fronts(surface,look,factor,peak,src=None,*,braking=False):
    """Sweep every exposed margin into its adjacent free interval.

    A span can carry a broad palm and narrow fingers in neighbouring rows.
    It can never displace an entire image row. Upper and lower bounds of a
    gap are shared so two facing strokes cannot seal the opening.
    """
    arc,_,_,_,toward,following,_,_=surface
    row,left,right,previous,upcoming=_outer_runs(surface,src)
    step,scale=arc.step,arc.scale
    d=arc.d[row]
    physical=arc.metric(d)
    width=(right-left+1)*step*physical
    for sign,edge,next_edge in ((1,right,upcoming),(-1,left,previous)):
        behind=sign>0
        margin_cols=np.minimum((right-left)//2,np.maximum(1,np.rint(2.8*scale/(step*physical)).astype('i')))
        q=edge-sign*margin_cols
        v=np.maximum(0.,toward[row,q])
        nxt=np.maximum(0.,following[row,q])
        response=_sat((v*factor/scale-look['threshold'])/look['ramp'])**look['curve']
        # Within one moving figure, reserve the broadest drawing for a moving
        # extremity or lock of hair rather than the translation of the torso.
        focus=_flat((v/max(.5,peak)-.30)/.46)
        power=response**1.6*(.23+.77*focus)
        continuity=_sat((nxt/np.maximum(v,.1)+.10)/.86)
        path=v*(.34+.66*continuity) if behind else np.minimum(nxt,v)*continuity
        root=sign*arc.s[edge]+.5*step
        free=(np.abs(next_edge-edge)-1)*step
        free=np.where((next_edge<0)|(next_edge>=len(arc.s)),1.e5,free)
        # A cut through the interior of a slow surface is not an outer edge.
        free=np.where((left==0)|(right==len(arc.s)-1),0.,free)
        cap=np.maximum(0.,free-1.9*scale/physical)*(.68 if behind else .24)
        wide=look['width']*scale
        if src is not None:
            sx,sy=_project(*arc.frame,arc.s[q],d)
            h,w=src['obj'].shape
            material=src['obj'][np.rint(sy).astype('i').clip(0,h-1),np.rint(sx).astype('i').clip(0,w-1)]
        else:
            material=np.zeros_like(q)
        amount=look['fill']*look['strength']*look['stretch']
        if behind:
            field,pressure_support=_stroke_field(arc,row,width,path,power,cap*physical,material,look,amount)
        for chain in _paths(row,edge,4.3*scale/step):
            if len(chain)*step<3.*scale:
                continue
            idx=np.asarray(chain,dtype='i')
            r=physical[idx]
            z=width[idx]
            stable=max(1,round(3.2*scale/step))
            x=step*np.arange(len(idx),dtype='f')
            flank=np.minimum(x,x[-1]-x)
            room=cap[idx]*r
            if behind:
                e=pressure_support[idx]
                pressure=field[idx]
            else:
                e=_soft(power[idx],stable)
                stock=_soft(z,stable)
                trail=_soft(path[idx],stable)*look['length']
                pressure=amount*e*np.minimum(np.minimum(trail*.038,stock*.12),wide*.112)
            if e.max()<.04:
                continue
            # Natural tapered tips are allowed to be steep. The same bounds
            # close the stroke at every real obstacle including a finger gap.
            thinning=_flat((z-1.35*scale)/(2.5*scale))
            upper=np.minimum(np.minimum(room,pressure*thinning),arc.radius*r*.78)
            gradient=11. if behind else 1.3
            limited=_ceiling(np.minimum(upper,flank*gradient),step*gradient)
            reach=np.minimum(upper,_soft(limited,max(1,round(1.38*scale/step))))/r
            if np.max(reach*r)<1.02*scale:
                continue
            if behind and braking and len(idx)*step>=2.*z.max():
                # On a slowing fan an isolated lobe deeper than the local
                # half-thickness reads as a bent finger. Release just this
                # narrow branch, leaving the broad palm and cuff active.
                top=int(np.argmax(reach*r))
                if (2.*reach[top]*r[top]>=z[top]
                        and np.count_nonzero(row==row[idx[top]])>=3):
                    continue
            # Smooth the measured pixel staircase locally; the last colour
            # sample always stays on the interior side of the true edge.
            base=root[idx]
            smooth=_soft(base,max(1,round(1.72*scale/step)))
            base=base+np.clip(smooth-base,-1.1*scale/r,1.1*scale/r)
            yield _Tip(d[idx[0]],base,z/r,reach,cap[idx],e,sign)


def _grid(arc,tip,extent,size):
    h,w=size
    dd=tip.start+np.arange(len(tip.root),dtype='f')*arc.step
    extent=np.asarray(extent)
    inner=tip.root-.49*tip.width
    outer=tip.root+extent
    px,py=_project(*arc.frame,tip.sign*np.r_[inner,.5*(inner+outer),outer],np.tile(dd,3))
    pad=5.+2.*arc.scale
    x0,x1=max(0,int(px.min()-pad)),min(w,int(px.max()+pad+1))
    y0,y1=max(0,int(py.min()-pad)),min(h,int(py.max()+pad+1))
    if x1<=x0 or y1<=y0:
        return
    t,d=_local(*arc.frame,np.arange(x0,x1,dtype='f')[None,:],np.arange(y0,y1,dtype='f')[:,None])
    y,x=np.where((d>=dd[0])&(d<dd[-1]))
    if not len(y):
        return
    s=tip.sign*t[y,x]
    d=d[y,x]
    index=(d-tip.start)/arc.step
    i=np.floor(index).astype('i').clip(0,len(dd)-2)
    f=_sat(index-i)
    def interp(field):
        return (1.-f)*field[i]+f*field[i+1]
    base=interp(tip.root)
    width=interp(tip.width)
    reach=interp(tip.reach)
    r=arc.metric(d)
    # A stroke borrows the outer colour, without magnifying interior
    # surface details (seams, printed marks) in proportion to its length.
    rim=np.minimum(.46*width,3.7*arc.scale/r)
    tail=interp(extent)
    keep=(s>=base-rim)&(s<base+tail+2.6*arc.scale/r)&(reach*r>.23)
    if not keep.any():
        return
    step=np.gradient(tip.root+tip.reach,arc.step)
    slope=interp(step)*r
    level=interp(tip.energy)
    return tuple(a[keep] for a in (x+x0,y+y0,s,d,base,width,reach,r,rim,slope,level))


def _flat_pigment(src,arc,tip,s,d,base,reach,r,X,Y,ok,good):
    """Pick a real, stable colour sample if a long smear would magnify a seam.

    In the unrolled strip, pool by (cross section, object, material). Compare
    overlapping depth bands with local variance, then choose an actual pixel
    of the most uniform band. Never average the colours into the artwork.
    Pixels inside the original figure and short strokes keep subpixel reads.
    """
    if tip.sign<0:
        return
    unit=arc.scale
    take=np.flatnonzero(ok & (s>=base) & (reach*r>4.*unit))
    if not len(take):
        return
    h,w=src['role'].shape
    # Match the rounded UV of the unfiltered path, including half-pixel ties.
    U=((X[take]+.5)/w).astype('f')
    V=(1.-(Y[take]+.5)/h).astype('f')
    ox=np.rint(U*w-.5).astype('i').clip(0,w-1)
    oy=np.rint((1.-V)*h-.5).astype('i').clip(0,h-1)
    rows=np.rint((d[take]-tip.start)/arc.step).astype('i').clip(0,len(tip.root)-1)
    groups,inverse=np.unique(np.stack((rows,src['obj'][oy,ox],src['mat'][oy,ox]),axis=1),
                             axis=0,return_inverse=True)
    inverse=inverse.ravel()
    centre=groups[:,0].astype('i')
    # Sample narrow overlapping strips, along the local curve of the edge.
    # The same technique works on near-vertical and reversed arcs.
    radius=max(1,round(1.55*unit/arc.step))
    offset=np.arange(-radius,radius+1)
    row=centre[:,None]+offset
    valid=(row>=0)&(row<len(tip.root))
    row=row.clip(0,len(tip.root)-1)
    cross=tip.start+row.astype('f')*arc.step
    z=arc.metric(cross)
    inset=np.arange(.75,5.,.5,dtype='f')*unit
    within=inset<(.48*tip.width[row]*z)[...,None]
    along=tip.root[row][...,None]-inset/z[...,None]
    x,y=_project(*arc.frame,along,cross[...,None])
    x=np.rint(x).astype('i')
    y=np.rint(y).astype('i')
    support=good(x,y)&valid[...,None]&within
    x=x.clip(0,w-1)
    y=y.clip(0,h-1)
    support&=((src['coverage'][y,x]>.95)&(src['obj'][y,x]==groups[:,1,None,None])
              &(src['mat'][y,x]==groups[:,2,None,None]))
    # Perceptual differences are used for ranking only. Preserve the original
    # scene-linear samples, upstream contours and compositing colour pipeline.
    colour=np.sqrt(np.clip(src['color'][y,x,:3],0.,1.))
    choices=[]
    for i in range(0,len(inset)-2,2):
        use=support[:,:,i:i+3]
        samples=colour[:,:,i:i+3]
        n=use.sum(axis=(1,2))
        weight=use/np.maximum(n,1)[:,None,None]
        mean=(weight[...,None]*samples).sum(axis=(1,2))
        error=((samples-mean[:,None,None,:])**2).sum(axis=3)
        spread=(weight*error).sum(axis=(1,2))
        # Reject isolated flecks. The central row must participate. A distant
        # band must be significantly cleaner than the nearest stable one.
        eligible=(n>=len(offset))&use[:,radius].any(axis=1)
        score=spread+(.011*i)**2
        cost=error+.00015*offset[None,:,None]**2
        pick=np.where(use,cost,np.inf).reshape(len(n),-1).argmin(axis=1)
        a,b=pick//3,pick%3+i
        choices.append((np.where(eligible,score,np.inf),a,b))
    scores,side,depth=(np.stack(part,axis=1) for part in zip(*choices))
    best=scores.argmin(axis=1)
    j=np.arange(len(best))
    a,b=side[j,best],depth[j,best]
    xx,yy=x[j,a,b],y[j,a,b]
    # Subpixel samples matter on ordinary gentle gradients. Switch only where
    # the same visible material contains an appreciable local transition.
    hi=np.where(support[...,None],colour,-np.inf).max(axis=(1,2))
    lo=np.where(support[...,None],colour,np.inf).min(axis=(1,2))
    varied=(hi-lo).max(axis=1)>.105
    change=(varied&(scores[j,best]<.005))[inverse]
    use=take[change]
    chosen=inverse[change]
    X[use]=xx[chosen]
    Y[use]=yy[chosen]


def _material_edge(outer,inner):
    """Ordered interface through an unrolled, contiguous two-material strip."""
    # Candidate k places all taps up to k on the exterior side.
    cost=(np.cumsum(inner,axis=1)+np.sum(outer,axis=1)[:,None]
          -np.cumsum(outer,axis=1)).astype('f')
    cost=cost[:,1:-2]
    state=cost[0]
    back=[]
    col=np.arange(len(state))
    for row in cost[1:]:
        neighbours=np.stack((state,np.r_[np.inf,state[:-1]]+1.,
                              np.r_[state[1:],np.inf]+1.))
        choice=np.argmin(neighbours,axis=0)
        back.append(np.array([0,-1,1])[choice])
        state=row+neighbours[choice,col]
    route=[int(np.argmin(state))]
    for change in reversed(back):
        route.append(route[-1]+int(change[route[-1]]))
    return np.asarray(route[::-1],'f')+1.5


def _seam_sample(src,u,v,support,rows,half):
    """One real colour per section. A covered tap near an interface can
    already be a composite of both pigments. Rank *observed* samples against
    the median on this bank, never paint with a manufactured median RGB.
    """
    offsets=np.arange(-half,half+1)
    neighbours=rows[:,None]+offsets
    valid=(neighbours>=0)&(neighbours<len(u))
    j=neighbours.clip(0,len(u)-1)
    # Repeated taps in an oblique section should count only once.
    keep=support.copy()
    same=(u[:,1:]==u[:,:-1])&(v[:,1:]==v[:,:-1])
    keep[:,1:]&=~(support[:,:-1]&same)
    included=keep[j]&valid[...,None]
    colour=np.sqrt(np.clip(src['color'][v[j],u[j],:3],0.,1.))
    # Only rows with a local sample reach this function.
    mid=np.nanmedian(np.where(included[...,None],colour,np.nan),axis=(1,2))
    dist=((colour-mid[:,None,None,:])**2).sum(axis=3)
    # A neighbouring section wins only if it offers a clearer pigment.
    cost=dist+.00015*offsets[None,:,None]**2
    flat=np.where(included,cost,np.inf).reshape(len(rows),-1).argmin(axis=1)
    y,x=np.divmod(flat,u.shape[1])
    chosen=j[np.arange(len(rows)),y]
    return u[chosen,x],v[chosen,x],mid,cost[np.arange(len(rows)),y,x]


def _teeth(x,y,outer):
    """Do adjacent, unbroken scanlines actually oscillate across this seam?"""
    if len(x)<8:
        return False
    # Each connected run has a unique start. Do not join distinct visible
    # islands (e.g. two fingers) just because they share an image row.
    for col,row in ((x,y),(y,x)):
        idx=np.lexsort((col,row))
        along,across,shade=col[idx],row[idx],outer[idx]
        gap=(np.diff(along)!=1)|(np.diff(across)!=0)
        start=np.r_[0,np.flatnonzero(gap)+1]
        switches=np.r_[~gap & (shade[1:]!=shade[:-1]),False]
        count=np.add.reduceat(switches,start)
        repeated=across[start[count>=3]]
        if np.any(np.diff(repeated)==1):
            return True
    return False


def _unbroken(src,good,x,y,u,v,key,left,right):
    """Validate the actual screen pixels, including gaps between arc taps."""
    dx=u-x
    dy=v-y
    steps=np.maximum(np.abs(dx),np.abs(dy))
    valid=np.ones(x.shape,bool)
    for hop in range(1,int(steps.max(initial=0))):
        take=np.nonzero(valid & (steps>hop))
        if not len(take[0]):
            break
        w=hop/steps[take]
        a=x[take]+np.rint(dx[take]*w).astype('i')
        b=y[take]+np.rint(dy[take]*w).astype('i')
        mat=src['mat'][b,a]
        valid[take]=good(a,b)&(src['coverage'][b,a]>.94)&(src['obj'][b,a]==key)&(
            (mat==left)|(mat==right))
    return valid


def _flat_source(src,arc,tip,s,d,base,reach,r,X,Y,ok,good,projection=None):
    # Preserve single-material interiors and gradients. In a long strip
    # skimming a boundary, one source texel can represent many destination
    # pixels. Nearest-label quantisation there would magnify every stair.
    if tip.sign<0:
        return
    scale=arc.scale
    margin=3.7*scale
    # A coherent boundary must span at least two entire pigment footprints.
    half=max(1,math.ceil(margin/arc.step))
    if projection is None or len(tip.root)<2*half+1:
        return _flat_pigment(src,arc,tip,s,d,base,reach,r,X,Y,ok,good)
    x,y,visible_dst=projection
    take=np.flatnonzero(ok & visible_dst & (reach*r>4.*scale) & ((base-s)*r<margin))
    if not len(take):
        return _flat_pigment(src,arc,tip,s,d,base,reach,r,X,Y,ok,good)
    uu,vv=X[take],Y[take]
    _flat_pigment(src,arc,tip,s,d,base,reach,r,X,Y,ok,good)
    h,w=src['role'].shape
    z=tip.start+np.arange(len(tip.root),dtype='f')*arc.step
    metric=arc.metric(z)
    pitch=.25*scale
    offsets=np.arange(3,27,dtype='f')*pitch
    rows=tip.root[:,None]-offsets/metric[:,None]
    qx,qy=_project(*arc.frame,rows,z[:,None])
    u,v=np.rint(qx).astype('i'),np.rint(qy).astype('i')
    visible=good(u,v)&(offsets<(.48*tip.width*metric)[:,None])
    u=u.clip(0,w-1);v=v.clip(0,h-1)
    obj=src['obj'][v,u]
    mat=src['mat'][v,u]
    visible&=src['coverage'][v,u]>.94
    # Never infer a seam through a hole or a third material.
    lane=slice(3,18)
    eligible=visible[:,lane].all(axis=1)&(obj[:,lane]==obj[:,3:4]).all(axis=1)
    pair=eligible&(mat[:,3]!=mat[:,17])
    if np.count_nonzero(pair)<half:
        return
    ids,counts=np.unique(np.stack((obj[pair,3],mat[pair,3],mat[pair,17]),axis=1),
                         axis=0,return_counts=True)
    cross=(d[take]-tip.start)/arc.step
    index=np.rint(cross).astype('i').clip(0,len(z)-1)
    a,_=_local(*arc.frame,uu,vv)
    depth=(base[take]-a)*r[take]
    px=np.rint(uu).astype('i').clip(0,w-1)
    py=np.rint(vv).astype('i').clip(0,h-1)
    orig_obj=src['obj'][py,px]
    orig_mat=src['mat'][py,px]
    for key,left,right in ids[counts>=half]:
        layer=visible&(obj==key)
        outer=layer&(mat==left)
        inner=layer&(mat==right)
        # The outer taps beyond the required strip cannot vote through
        # a hole, another object or a third material.
        connected=outer|inner
        # Interleaved materials at large scale can fit between arc samples.
        if pitch>1.:
            link=_unbroken(src,good,u[:,:-1],v[:,:-1],u[:,1:],v[:,1:],key,left,right)
            connected[:,1:]&=link
            connected[:,:-1]&=link
        connected[:,:4]=np.logical_and.accumulate(connected[:,3::-1],axis=1)[:,::-1]
        connected[:,17:]=np.logical_and.accumulate(connected[:,17:],axis=1)
        outer&=connected
        inner&=connected
        # Follow just the first transition in this direction. A narrow
        # pinstripe, junction, or several alternating stripes are left alone.
        order=(outer[:,:8].sum(axis=1)>=3)&(inner[:,12:].sum(axis=1)>=4)
        valid=eligible&order&connected[:,lane].all(axis=1)
        linked=_unbroken(src,good,u[:-1,lane],v[:-1,lane],
                         u[1:,lane],v[1:,lane],key,left,right).all(axis=1)
        valid[1:]&=linked
        returns=(inner[:,:-1]&outer[:,1:]).any(axis=1)
        # Split at every continuing return edge in the source. Keep the
        # stripe, never interpolate across it, and let each remaining piece
        # establish its own projection evidence. A lone step can be digital.
        stripe=returns[:-1]&returns[1:]
        valid[:-1]&=~stripe
        valid[1:]&=~stripe
        runs=np.flatnonzero(np.diff(np.r_[False,valid,False])).reshape(-1,2)
        for start,end in runs:
            if end-start<2*half+1:
                continue
            band=(orig_obj==key)&((orig_mat==left)|(orig_mat==right))
            span=band&(index>=start)&(index<end)
            place=take[span]
            if not _teeth(x[place],y[place],orig_mat[span]==left):
                continue
            local=slice(start,end)
            line=offsets[0]+pitch*_material_edge(outer[local],inner[local])
            line=_soft(line,half)
            target=np.interp(cross,np.arange(start,end),line)
            active=span&(np.abs(depth-target)<1.55*scale)
            if not np.any(active):
                continue
            for side,mask,sign in ((left,outer,-1.),(right,inner,1.)):
                use=np.flatnonzero(active & (((depth<target) if sign<0 else (depth>=target))))
                if not len(use):
                    continue
                # Only the contiguous pigment on the relevant side of
                # the ordered seam participates. Stay inside this one run.
                bank=mask[local]&(sign*(offsets-line[:,None])>0)
                if sign<0:
                    bank&=np.cumsum(np.diff(bank.astype('i'),axis=1,
                                            prepend=0)==1,axis=1)==1
                else:
                    bank&=(np.cumsum(np.diff(bank[:,::-1].astype('i'),axis=1,
                                             prepend=0)==1,axis=1)==1)[:,::-1]
                use=use[bank[index[use]-start].any(axis=1)]
                if not len(use):
                    continue
                rid,rev=np.unique(index[use]-start,return_inverse=True)
                rev=rev.ravel()
                radius=max(1,round(1.55*scale/arc.step))
                px1,py1,mid,cost=_seam_sample(src,u[local],v[local],bank,rid,radius)
                dst=take[use]
                # Retain an equally good variance-selected pixel if it
                # belongs to the same continuous bank on this section.
                sx,sy=X[dst],Y[dst]
                inside=bank[rid[rev]]&(u[index[use]]==sx[:,None])&(v[index[use]]==sy[:,None])
                ix=np.rint(sx).astype('i').clip(0,w-1)
                iy=np.rint(sy).astype('i').clip(0,h-1)
                old=np.sqrt(np.clip(src['color'][iy,ix,:3],0.,1.))
                keep=inside.any(axis=1)&(((old-mid[rev])**2).sum(axis=1)<=cost[rev])
                replace=(~keep)&_unbroken(src,good,px[use],py[use],px1[rev],py1[rev],
                                          key,left,right)
                X[dst[replace]]=px1[rev[replace]]
                Y[dst[replace]]=py1[rev[replace]]


def _pigment(src,arc,tip,p,role,s,d,base,width,reach,r,rim,*,projection=None):
    """Extend the actual upstream pigment. Prefer subpixel reads when the
    four neighbours agree on the moving surface. At narrow edges stay inside.
    """
    h,w=src['role'].shape
    amount=_sat((s-base+rim)/np.maximum(.01,rim+reach))
    inset=np.minimum(.42*width,2.15*arc.scale/r)
    origin=base-rim+(rim-inset)*(1.-(1.-amount)**1.35)
    X,Y=_project(*arc.frame,tip.sign*origin,d)
    def good(x,y):
        inside=(x>=0)&(x<w)&(y>=0)&(y<h)
        x,y=x.clip(0,w-1),y.clip(0,h-1)
        speed=src['vector'][y,x,:2]
        return (inside & (src['role'][y,x]==role) & (np.abs(src['depth'][y,x]/p.depth-1.)<.11)
                & (src['coverage'][y,x]>.54) & (_dot(speed,p.back)>0.))
    ox,oy=np.floor(X).astype('i'),np.floor(Y).astype('i')
    ok=good(ox,oy)&good(ox+1,oy)&good(ox,oy+1)&good(ox+1,oy+1)
    if not ok.all():
        # Coverage changes at a very oblique edge. Look inwards on this
        # span only; never borrow from another finger or from the background.
        for offset in range(1+math.ceil(2.5*arc.scale)):
            ids=np.flatnonzero(~ok)
            if not ids.size:
                break
            distance=np.minimum(.5*width[ids],base[ids]-origin[ids]+offset/r[ids])
            x,y=_project(*arc.frame,tip.sign*(base[ids]-distance),d[ids])
            x=np.rint(x).astype('i')
            y=np.rint(y).astype('i')
            chosen=good(x,y)
            indices=ids[chosen]
            X[indices]=x[chosen]
            Y[indices]=y[chosen]
            ok[indices]=True
    _flat_source(src,arc,tip,s,d,base,reach,r,X,Y,ok,good,projection)
    return X,Y,ok,amount


def _lines(tip,arc,look,p):
    if tip.sign<0 or not look['density'] or not look['line']:
        return []
    d=tip.start+np.arange(len(tip.root),dtype='f')*arc.step
    r=arc.metric(d)
    force=tip.reach*r*tip.energy
    scale=arc.scale
    active=np.count_nonzero(force>2.*scale)*arc.step
    if active<4.*scale:
        return []
    count=min(8,max(1,round(active*look['density']/(19.*scale))))
    seed=p.key^(look['seed']*821)
    result=[]
    strength=_soft(force,max(1,round(2.6*scale/arc.step)))
    for k in range(count):
        i=int(np.argmax(strength))
        if strength[i]<1.8*scale:
            break
        t=tip.reach[i]
        random=(_stable(seed+91*k)-.5)*look['scatter']
        length=min(.85*tip.clearance[i]-t,t*(.37+.31*random))
        if length*r[i]>1.15*scale:
            result.append((d[i],length, (.48+.20*random)*look['line']*scale,
                           float(min(1.,look['density']/.32)*tip.energy[i])))
        strength*=_flat(np.abs(d-d[i])/max(7.*scale,active/(1.18*count)))
    return result


def _over(out,x,y,colour,alpha):
    use=alpha>.0001
    if use.any():
        i,j=x[use],y[use]
        a=_sat(alpha[use,None])
        prev=out[j,i]
        prev[:,:3]+=(colour-prev[:,:3])*a
        prev[:,3:]+=(1.-prev[:,3:])*a
        out[j,i]=prev


def _visible_ink(out,warp,decor,scale,look):
    """The merged coverage owns the silhouette, including at intersections.

    Remove decoration buried in the union of opaque spans. Restrain the
    operation to the current drawing. Underlying strokes, tint and history
    keep their original coverage. All three inputs are premultiplied.
    """
    y,x=np.where(decor[...,3]>0.)
    if not len(x):
        return
    alpha=warp[...,3]
    h,w=alpha.shape
    buried=alpha[y,x].copy()
    width_px=min(1.25,look['line']*.29)*scale
    radius=max(1,math.ceil(.7*width_px+.5))
    # At an image edge the outermost pixel is the only known neighbour.
    for dy in range(-radius,radius+1):
        j=(y+dy).clip(0,h-1)
        for dx in range(-radius,radius+1):
            np.minimum(buried,alpha[j,(x+dx).clip(0,w-1)],out=buried)
    ink=decor[y,x]*(1.-buried[:,None])
    out[y,x]=ink+out[y,x]*(1.-ink[:,3:])


def _apply(out,warp,priority,current,src,p,arc,tip,role,look,age,decor=None):
    if decor is None:
        decor=out
    lines=_lines(tip,arc,look,p)
    if age and not lines:
        return False
    span=max((l[1] for l in lines),default=0.)
    grid=_grid(arc,tip,tip.reach+span,out.shape[:2])
    if grid is None:
        return False
    x,y,s,d,base,width,reach,r,rim,slope,energy=grid
    label=current['role'][y,x]
    z=current['depth'][y,x]
    tangent=_dot(current['vector'][y,x,:2],p.back)
    belongs=(label==role)&(tangent>0.)&(np.abs(z/p.depth-1.)<.11)
    front=(label!=4)&((z>=p.depth*.975)|belongs)
    scale=arc.scale
    strength=_flat((reach*r-.23)/max(1.,scale*1.65))
    limit=base+reach
    signed=(limit-s)*r/np.sqrt(1.+slope*slope)
    outline=np.asarray(look['ink'],'f')
    accent=np.asarray(look['edge'],'f')
    used=False
    if not age:
        coverage=_sat(signed+.5)*strength
        # The added colour comes only from the original visible foreground.
        # Avoid moving a near object or an unselected part of the same actor.
        valid=front & ((s>base-1.5*scale/r)|belongs) & (coverage>.0001)
        if valid.any():
            X,Y,ok,amount=_pigment(src,arc,tip,p,role,s,d,base,width,reach,r,rim,
                                   projection=(x,y,valid&(p.power*coverage>priority[y,x])))
            rank=p.power*coverage
            chosen=valid&ok&(rank>priority[y,x])
            if chosen.any():
                u,v=x[chosen],y[chosen]
                h,w=out.shape[:2]
                warp[v,u,0]=(X[chosen]+.5)/w
                warp[v,u,1]=1.-(Y[chosen]+.5)/h
                warp[v,u,2]=1.
                warp[v,u,3]=coverage[chosen]
                priority[v,u]=rank[chosen]
                used=True
                if look['tint']>0.:
                    _over(out,u,v,np.asarray(look['dye'],'f'),
                          look['tint']*coverage[chosen]*amount[chosen]**1.3)
        if look['density'] and look['line']:
            # A new outside contour replaces the absorbed ink rim. Thickness is
            # measured across the final edge rather than along the motion.
            width_px=min(1.25,look['line']*.29)*scale
            ring=_sat(.5+.5*width_px-np.abs(signed-.2*width_px))
            ring*=strength*front*_sat(look['density']*5.)*_sat(width_px)
            _over(decor,x,y,outline,.65*ring)
    for centre,length,wgt,opacity in lines:
        # When braking, the wet accent may persist but the actor always
        # returns to the real silhouette. Only its footprint is animated.
        residual=1.-age if look['stop']=='SHRINK' else 1.
        run=length*residual
        root=base+reach*residual
        fraction=_sat((s-root+.24*run)/max(.1,1.24*run))
        taper=(4.*fraction*(1.-fraction))**look['sharpness']*(1.-fraction*.74)
        width_px=wgt*taper
        line_alpha=front*opacity*min(1.,look['strength'])*(1.-age)
        if age and look['stop']=='BREAK':
            line_alpha*=np.mod(np.floor(s/(scale*4))*1.618,1.)>=age
        dark=_sat(.5+.5*width_px-np.abs(d-centre))*_sat(width_px)
        _over(decor,x,y,outline,line_alpha*dark*.94)
        if look['accent']:
            bright=_sat(.5+.38*width_px-np.abs(d-centre-wgt*.94))*_sat(width_px)
            _over(decor,x,y,accent,line_alpha*bright*look['accent'])
        used|=bool(np.any(dark*line_alpha>.0001))
    return used


def draw(out,warp,current,history,role,look,factor,age,since):
    scale=out.shape[0]/540.
    src=history[0]
    candidates=_patches(src,role,look,factor,bool(age))
    if not candidates:
        return 0
    decor=None
    if not age and look['density'] and look['line']:
        decor=np.zeros_like(out)
    priority=np.zeros(out.shape[:2],'f')
    occupied=np.zeros(out.shape[:2],bool)
    reserved=None
    prior=[]
    total=0
    gate=max(.35,look['threshold']*scale/factor)
    for p in sorted(candidates,key=lambda p: float(_norm(p.back))*p.power,reverse=True):
        if (p.power<.105 or not math.isfinite(p.depth) or p.depth<=0.):
            continue
        x,y=np.rint(p.centre).astype(int)
        if not (0<=x<out.shape[1] and 0<=y<out.shape[0]) or occupied[y,x]:
            continue
        if age and any(s['obj'][y,x]!=p.key or s['role'][y,x]!=role or
                       _norm(s['vector'][y,x,:2])>gate for s in since):
            continue
        if any(float(_norm(p.centre-b.centre))<97.*scale and
               abs(p.depth-b.depth)<.064*b.depth and
               _dot(_dir(p.back),_dir(b.back))>.67 for b in prior):
            continue
        peak=max(float(_norm(b.back)) for b in candidates
                 if float(_norm(b.centre-p.centre))<241.*scale)
        if float(_norm(p.back))<.32*peak:
            continue
        surface=_surface(src,p,scale,role,gate)
        if surface is None:
            continue
        arc=surface[0]
        X,Y=surface[-2:]
        if np.mean(occupied[Y,X])>.58:
            continue
        if reserved is not None and np.mean(reserved[Y,X])>.12:
            continue
        mark=False
        if not age:
            from .motion_terminal import draw_terminal
            from .motion_strike import draw_hand
            mark=draw_terminal(out,warp,priority,src,p,surface,role,look,factor,decor)
            if not mark:
                mark=draw_hand(out,warp,priority,src,p,surface,role,look,factor,decor)
        if mark:
            if reserved is None:
                reserved=np.zeros_like(occupied)
            reserved[Y,X]=True
        else:
            onward=-float(_dot(p.forward,p.back))/max(.01,float(_norm(p.back)))
            for tip in _fronts(surface,look,factor,peak,src,braking=not age and onward<gate):
                mark|=_apply(out,warp,priority,current,src,p,arc,tip,role,look,age,decor)
        if mark:
            total+=1
            prior.append(p)
            occupied[Y,X]=True
    if decor is not None:
        _visible_ink(out,warp,decor,scale,look)
    return total

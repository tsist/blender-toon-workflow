# SPDX-License-Identifier: GPL-3.0-or-later
"""A single moving outline for a strongly swept, open extremity.

The fork, palm and wrist are observations in an unrolled 2D velocity patch,
not a skeleton or a named mesh. A plain silhouette, separated fingers without
a common root, a slow gesture and disoccluded fragments keep the normal path.
"""
import math
from dataclasses import dataclass

import numpy as np

from .motion_stretch import (_project, _local, _outer_runs, _over, _soft,
                             _norm, _dot, _sat, _flat, _stable, _ceiling,
                             _Tip, _pigment)


@dataclass
class _Hand:
    rows: np.ndarray
    x: np.ndarray
    front: np.ndarray
    back: np.ndarray
    palm: int
    wrist: int
    fork: int
    span: float
    drive: float
    sign: int
    velocity: float


def _runs(mask):
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return zip(edges[::2],edges[1::2])


def _hand(src,p,surface,role,look,factor):
    """Seek parallel, thin intervals joining a single broader, slower span."""
    arc=surface[0]
    unit=arc.scale
    step=arc.step
    speed=float(_norm(p.back))
    ahead=float(_norm(p.forward))
    fresh=-float(_dot(p.back,p.forward))/max(.01,speed*ahead)
    if (speed*factor<max(34.,look['threshold'])*unit or p.power<.32
            or ahead<.28*speed or fresh<.05):
        return
    row,l,r,_,_=_outer_runs(surface,src)
    if len(row)<12:
        return
    z=arc.d[row]
    metric=arc.metric(z)
    col=(l+r)//2
    x,y=_project(*arc.frame,arc.s[col],z)
    h,w=src['role'].shape
    x=np.rint(x).astype('i').clip(0,w-1)
    y=np.rint(y).astype('i').clip(0,h-1)
    obj=src['obj'][y,x]
    v=surface[4][row,col]
    near=np.abs(src['depth'][y,x]/p.depth-1.)<.049
    own=(obj==p.key)&near
    width=(r-l+1)*step*metric
    supported=(src['role'][y,x]==role)&near&(v>.355*speed)
    narrow=(supported&own&(width>1.45*unit)&(width<.255*p.span)
            &(v>.69*speed)&(v<1.36*speed))
    size=len(arc.d)
    forked=np.bincount(row[narrow],minlength=size)>=3
    if not forked.any():
        return
    # Permit one aliased scanline. Do not concatenate two distinct fans.
    forked[1:-1]|=forked[:-2]&forked[2:]
    f0,f1=max(_runs(forked),key=lambda pair:pair[1]-pair[0])
    if (f1-f0)*step<max(4.*unit,.10*p.span):
        return
    def limits(mask):
        a=np.full(size,len(arc.s),'i')
        b=np.full(size,-1,'i')
        np.minimum.at(a,row[mask],l[mask])
        np.maximum.at(b,row[mask],r[mask])
        return a,b
    a,b=limits(narrow)
    extent=(b-a+1)*step*arc.metric(arc.d)
    span=float(np.median(extent[f0:f1]))
    if not 9.*unit<span<1.52*p.span or (f1-f0)*step<.18*span:
        return
    fingers=narrow&(row>=f0)&(row<f1)
    if float(np.median(width[fingers]))>.24*span or np.std(v[fingers])>.165*speed:
        return
    left,right=limits(supported)
    centre=(f0+f1)//2
    alive=right>=left
    alive[1:-1]|=alive[:-2]&alive[2:]
    start,stop=next((a,b) for a,b in _runs(alive) if a<=centre<b)
    sign=1 if centre-start<stop-1-centre else -1
    rows=np.arange(start,stop)[::sign]
    rows=rows[right[rows]>=left[rows]]
    if not len(rows):
        return
    axis=sign*(arc.d[rows]-arc.d[rows[0]])
    fork=int(np.argmin(np.abs(rows-centre)))
    if not .12*span<axis[fork]<1.14*span:
        return
    # The nearby broad run must have the same object as the parallel ends.
    # The sleeve beyond the wrist can be a different moving object.
    solid=np.zeros(size,'f')
    good=own&supported
    np.maximum.at(solid,row[good],width[good])
    stable=max(1,round(1.65*unit/step))
    breadth=_soft(solid[rows],stable)
    palm=np.flatnonzero((axis>axis[fork])&(axis<axis[fork]+1.2*span)&(breadth>.57*span))
    if not len(palm):
        return
    palm=int(palm[0])
    if axis[-1]-axis[palm]<1.*span:
        return
    front=arc.s[left[rows]]-.5*step
    back=arc.s[right[rows]]+.5*step
    size_px=_soft((back-front)*arc.metric(arc.d[rows]),stable)
    possible=np.flatnonzero((axis>=axis[palm]+.44*span)&(axis<=axis[palm]+1.38*span)
                            &(axis<axis[-1]-.45*span))
    if not len(possible):
        return
    wrist=int(possible[np.argmin(size_px[possible])])
    if not .23*span<size_px[wrist]<1.22*span:
        return
    # Drive by actual travel across the visible width. A change of direction
    # or an upcoming stop lowers it without needing per-shot timing.
    travel=(.77*speed+.23*min(ahead,1.25*speed))*factor
    response=_sat((speed*factor/unit-look['threshold'])/look['ramp'])**look['curve']
    strength=float(_flat((travel/span-1.06)/1.05)*_flat((fresh-.05)/.45)*response)
    gain=look['fill']*look['strength']*look['stretch']
    drive=strength*min(1.,gain)
    if drive<.20:
        return
    return _Hand(rows,axis,front,back,palm,wrist,fork,span,drive,sign,travel)


@dataclass
class _Flow:
    centre: float
    root: float
    distance: float
    towards_tip: float
    towards_arm: float
    bend: float


def _flow_paths(arc,hand,look):
    """Travel along the observed sweep. Pressure now varies with path length.

    The actual distal arc supplies the long gesture. A narrower pen ending
    earlier follows the sleeve. The shorter nib at the edge of the joined
    fingertips never receives a full gesture of its own.
    """
    w=hand.span
    x=hand.x
    palm=x[hand.palm]
    fork=x[hand.fork]
    wrist=x[hand.wrist]
    arm=min(x[-1]-wrist,1.78*w)
    main=palm+.12*(wrist-palm)
    sleeve=wrist+.34*arm
    side=.61*fork
    size=np.clip(look['width']*arc.scale/(.59*w),.36,1.36)
    gain=hand.drive*max(1.,look['fill']*look['stretch']*look['strength'])
    def make(at,far,near,length,bend):
        seed=(np.abs(x-at)<max(arc.step,.13*w))
        root=float(np.median(hand.back[seed])) if seed.any() else float(np.interp(at,x,hand.back))
        depth=arc.d[hand.rows[0]]+hand.sign*at
        radius=arc.radius*arc.metric(depth)
        chord=hand.velocity*arc.metric(depth)
        # A measured chord gives an angle in the fitted motion plane.
        angle=2.*math.asin(min(.68,chord/(2.*radius)))
        path=length*min(arc.radius*angle*.444*look['length']*gain,4.36*w,1.35*arc.radius)
        path=max(.5,min(path,1.52*arc.radius-root))
        return _Flow(at,root,path,far*size,near*size,bend*w)
    return (make(main,.80*(main-side),1.06*(wrist-main)+.24*w,1.,-.065),
            make(sleeve,sleeve-wrist+.34*w,.58*arm,.68,.045),
            make(side,.59*side,.50*(main-side),.21,-.05))


def _sweep_distance(stroke,s,cross,metric,sharpness,pickup=None):
    """Signed distance to a tapered streamline, positive inside its rails."""
    root=stroke.root
    length=stroke.distance
    if pickup is not None:
        # Move the start only. The same tip, distance limit and accents
        # still meet at stroke.root + stroke.distance.
        root=root-pickup
        length=length+pickup
    t=_sat((s-root)/length)
    tail=1.-t
    # Rapid convergence through the broad root, a thin held arc and a point.
    fall=5.6+1.15*sharpness
    wave=np.exp(-t*fall)
    taper=tail*(.252+.748*wave)
    dt=-(.252+.748*wave*(1.+fall*tail))/length
    delta=stroke.bend*(t*(2.-t))
    drift=stroke.bend*2.*tail/length
    dist=cross-(stroke.centre+delta)
    half=np.where(dist<0.,stroke.towards_tip,stroke.towards_arm)
    gradient=np.where(dist<0.,drift-half*dt,drift+half*dt)
    normal=np.where(s>root,np.hypot(1.,gradient/metric),1.)
    sides=(half*taper-np.abs(dist))/normal
    return np.minimum(sides,(stroke.root+stroke.distance-s)*metric)


def _visible_seeds(src,p,arc,hand,role):
    """Index visible source pixels without selecting a new row winner.

    First and last neighbouring trusted samples use a labelled distance
    transform along the local tangent. A missing centre belongs to a short
    branch gap only if it has matching, unobstructed samples on both sides.
    """
    d=arc.d[hand.rows]
    s=arc.s
    X,Y=_project(*arc.frame,s[None,:],d[:,None])
    h,w=src['role'].shape
    x=np.rint(X).astype('i').clip(0,w-1)
    y=np.rint(Y).astype('i').clip(0,h-1)
    label=src['role'][y,x]
    depth=src['depth'][y,x]
    obj=src['obj'][y,x]
    velocity=src['vector'][y,x,:2]
    direct=_dot(velocity,p.back)>.17*_dot(p.back,p.back)
    inside=((X>=0.)&(X<w)&(Y>=0.)&(Y<h)&(s>=hand.front[:,None])&(s<=hand.back[:,None]))
    match=(label==role)&direct&(np.abs(depth/p.depth-1.)<.055)
    real=inside&match&(src['coverage'][y,x]>.91)
    # Exclude partially covered outline taps on each side of the margin.
    k=max(1,round(1.18*arc.scale/arc.step))
    core=real.copy()
    for offset in range(1,k+1):
        core[:,offset:]&=real[:,:-offset]
        core[:,:-offset]&=real[:,offset:]
    core[:,:k]=False
    core[:,-k:]=False
    skin=core&(obj==p.key)
    row,col=np.where(skin)
    if not len(row):
        return
    # Filter out thin interior inks. The dominant face colour is discovered
    # strictly inside the branch area of the same object on this exposure.
    band=hand.x[row]<hand.x[hand.palm]
    if not band.any():
        return
    vals,cnt=np.unique(src['mat'][y[row[band],col[band]],x[row[band],col[band]]],return_counts=True)
    skin&=src['mat'][y,x]==vals[np.argmax(cnt)]
    columns=np.arange(len(s),dtype='i')
    barrier=(label==4)|(~match&((depth<.989*p.depth)|((label==role)&(depth<1.012*p.depth))))
    lower=np.maximum.accumulate(np.where(skin|barrier,columns,-1),axis=1)
    upper=np.minimum.accumulate(np.where(skin|barrier,columns,len(s))[:,::-1],axis=1)[:,::-1]
    # Thin ends may provide reliable silhouette evidence even when erosion
    # left no colour-safe core. Keep the barrier in both searches.
    edge=real&(obj==p.key)
    low_edge=np.maximum.accumulate(np.where(edge|barrier,columns,-1),axis=1)
    high_edge=np.minimum.accumulate(np.where(edge|barrier,columns,len(s))[:,::-1],axis=1)[:,::-1]
    return x,y,skin,lower,upper,edge,low_edge,high_edge


def _join_fingers(src,p,arc,hand,field,u,t,r,start,end):
    """Join the roots in the flow direction. Leave short real fingertips."""
    x,y,solid,left,right,edge,low_edge,high_edge=field
    i=np.searchsorted(hand.x,t).clip(1,len(hand.x)-1)
    i-=(np.abs(t-hand.x[i-1])<np.abs(hand.x[i]-t))
    j=np.rint((u-arc.s[0])/arc.step).astype('i').clip(0,len(arc.s)-1)
    a=left[i,j].clip(0,len(arc.s)-1)
    b=right[i,j].clip(0,len(arc.s)-1)
    # Keep colour ownership strict. If only one finger has interior
    # pigment, require the other side to be confirmed by the actual
    # moving silhouette, with no intervening occluder.
    left_ok=solid[i,a]
    right_ok=solid[i,b]
    pair=left_ok&right_ok
    near=np.where(u-arc.s[a]<=arc.s[b]-u,a,b)
    single=left_ok^right_ok
    if single.any():
        k=np.flatnonzero(single)
        ii,jj=i[k],j[k]
        lo=np.where(left_ok[k],a[k],low_edge[ii,jj])
        hi=np.where(right_ok[k],b[k],high_edge[ii,jj])
        valid=(lo>=0)&(hi<len(arc.s))&(lo<jj)&(hi>jj)
        pos=k[valid]
        low,high=lo[valid],hi[valid]
        pair[pos]=edge[i[pos],low]&edge[i[pos],high]
        near[pos]=np.where(left_ok[pos],a[pos],b[pos])
        a[pos],b[pos]=low,high
    gap=(b-a)*r*arc.step
    dist=np.abs(u-arc.s[near])*r
    depth=hand.x[hand.fork]
    palm=hand.x[hand.palm]
    pos=_sat((u-start)/np.maximum(.01,end-start))
    # Bias the opening obliquely with local support. The shallow scallops
    # between fingers remain visible without turning them into bent hooks.
    cut=depth*(.39+.23*(1.-pos))+.63*dist
    edge=(u-start)*r
    promote=(pair&~solid[i,j]&(gap<=.68*hand.span)
             &(edge>1.3*arc.scale)&(u<=end)&(t<palm+.58*hand.span))
    alpha=np.where(promote,_sat(t-cut+.5),0.)
    # A nearest boundary texel can be a varying penumbra even at full
    # coverage. Use the medial texel of a contiguous, same-pigment strip.
    # Only the donor changes. Distances and the footprint stay fixed.
    k=np.flatnonzero(alpha>0.)
    if len(k):
        pos=near[k]
        inward=np.where(pos==a[k],-1,1)
        last=pos.copy()
        for _ in range(max(1,round(3.*arc.scale/arc.step))):
            nxt=(last+inward).clip(0,len(arc.s)-1)
            last=np.where(solid[i[k],nxt],nxt,last)
        near[k]=(pos+last)//2
    return x[i,near],y[i,near],alpha


def _mixed_edge(src,p,role,x,y,block,*,scene=(1,)):
    """Avoid propagating a false collision from a mixed silhouette.

    EEVEE's data passes describe the centre sample, while the Cryptomatte
    winner is selected by total weight. Only a verified character / distant
    scene boundary may pass this path test. No change to colour or masks.
    """
    if role!=2 or 'alt_obj' not in src or 'alt_coverage' not in src:
        return
    yy,xx=np.where(block)
    if not len(xx):
        return
    a,b=x[yy,xx],y[yy,xx]
    weight=src['coverage'][b,a]
    minor=src['alt_coverage'][b,a]
    v=src['vector'][b,a,:2]
    depth=src['depth'][b,a]
    # Require a near-even mixture, local motion and a credible depth.
    candidate=(np.isin(src['role'][b,a],scene)&(src['alt_obj'][b,a]==p.key)
               &(src['obj'][b,a]!=p.key)&(minor>=.35)&(weight+minor>.90)
               &(weight<=.65)&(np.abs(depth/p.depth-1.)<.049)
               &(_norm(v-p.back)<.35*_norm(p.back)))
    if not candidate.any():
        return
    yy,xx,a,b,v,depth=(t[candidate] for t in (yy,xx,a,b,v,depth))
    h,w=src['role'].shape
    own=np.zeros(len(a),bool)
    far=own.copy()
    for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
        i=(a+dx).clip(0,w-1)
        j=(b+dy).clip(0,h-1)
        label=src['role'][j,i]
        obj=src['obj'][j,i]
        z=src['depth'][j,i]
        own|=((label==role)&(obj==p.key)&(src['coverage'][j,i]>.9)
              &(np.abs(z-depth)<.005*p.depth)
              &(_norm(src['vector'][j,i,:2]-v)<.05*_norm(p.back)))
        far|=(np.isin(label,scene)&(obj==src['obj'][b,a])&(z>1.012*p.depth))
    allow=own&far
    block[yy[allow],xx[allow]]=False


def _air(src,p,arc,hand,role,t,far,end):
    """Clip to the first occluder on the way out, not just the destination."""
    d=arc.d[hand.rows[0]]+hand.sign*t
    step=arc.step
    extra=np.arange(0.,max(0.,float(np.max(end-far)))*1.45+6.*arc.scale,step,dtype='f')
    s=far[:,None]+extra
    x,y=_project(*arc.frame,s,d[:,None])
    h,w=src['role'].shape
    valid=(x>=0)&(x<w)&(y>=0)&(y<h)
    x=np.rint(x).astype('i').clip(0,w-1)
    y=np.rint(y).astype('i').clip(0,h-1)
    target=src['role'][y,x]
    z=src['depth'][y,x]
    active=(_dot(src['vector'][y,x,:2],p.back)>.25*_dot(p.back,p.back))
    same=(target==role)&active&(np.abs(z/p.depth-1.)<.049)
    block=valid&~same&((target==4)|(z<.989*p.depth)|((target==role)&(z<1.012*p.depth)))
    _mixed_edge(src,p,role,x,y,block)
    where=np.where(block.any(axis=1),np.argmax(block,axis=1)*step,1.e5)
    # Obstacle distance belongs to the same physical neighbourhood in every
    # row. Limit slope only at a collision, never between stylised cusps.
    room=np.maximum(0.,where-1.6*arc.scale/arc.metric(d))
    room=_ceiling(room,step*4.4)
    return np.minimum(end,far+room),far+room


def _field_grid(arc,hand,t,left,right,scale,size):
    """Rasterise the curved profile in screen space at pixel centres."""
    h,w=size
    d=arc.d[hand.rows[0]]+hand.sign*t
    span=right-left
    marks=np.linspace(0.,1.,8,dtype='f')[:,None]
    hx,hy=_project(*arc.frame,left+span*marks,d[None,:])
    pad=5.*scale+2.
    l=max(0,int(hx.min()-pad))
    r=min(w,int(hx.max()+pad+1))
    a=max(0,int(hy.min()-pad))
    b=min(h,int(hy.max()+pad+1))
    if l>=r or a>=b:
        return
    s,z=_local(*arc.frame,np.arange(l,r,dtype='f')[None,:],np.arange(a,b,dtype='f')[:,None])
    u=(z-d[0])*hand.sign+t[0]
    y,x=np.where((u>=t[0]-.5)&(u<=t[-1]+.5))
    if not len(y):
        return
    return x+l,y+a,s[y,x],u[y,x],arc.metric(z[y,x])


def _wetted_edge(arc,hand,t,body,room):
    """Only the real outer edge supplies trailing colour on this exposure."""
    rows=hand.rows
    # _pigment expects increasing physical depth even when this gesture is
    # oriented toward decreasing d. The root and width use the actual runs.
    order=slice(None,None,hand.sign)
    return _Tip(arc.d[rows[order][0]],hand.back[order],
                (hand.back-hand.front)[order],body[order],room[order],
                np.ones_like(t),1)


def draw_hand(out,warp,priority,src,p,surface,role,look,factor,decor):
    hand=_hand(src,p,surface,role,look,factor)
    if hand is None or hand.drive<.50:
        return False
    arc=surface[0]
    scale=arc.scale
    field=_visible_seeds(src,p,arc,hand,role)
    if field is None:
        return False
    paths=_flow_paths(arc,hand,look)
    t=hand.x
    w=hand.span
    d=arc.d[hand.rows]
    metre=arc.metric(d)
    # The broad root joins the palm, wrist and sleeve. Only a narrow strand
    # persists all the way to the previous position.
    wrist=t[hand.wrist]
    fork=t[hand.fork]
    stop=min(t[-1],wrist+1.78*w)
    extension=min(.35*w,.084*hand.velocity)*hand.drive
    connected=extension*_flat((t-.38*fork)/max(.01,fork*.82))*_flat((stop-t)/(.72*w))
    connected*=min(1.5,look['length']*.5)
    limit=max(q.root+q.distance for q in paths)
    far=np.maximum(hand.back+connected/metre,limit)
    _,room=_air(src,p,arc,hand,role,t,hand.back,far)
    outer=np.minimum(room,far+(.26*paths[0].distance if decor is not None else 0.))
    grid=_field_grid(arc,hand,t,hand.front,outer,scale,out.shape[:2])
    if grid is None:
        return False
    x,y,s,c,r=grid
    def sample(series):
        return np.interp(c,t,series).astype('f')
    start=sample(hand.front)
    end=sample(hand.back)
    clear=sample(room)
    inside=(s>=start)&(s<clear)&(c>0.)&(c<stop)
    if not inside.any():
        return False
    x,y,s,c,r,start,end,clear=[key[inside] for key in (x,y,s,c,r,start,end,clear)]
    z=src['depth'][y,x]
    label=src['role'][y,x]
    moving=_dot(src['vector'][y,x,:2],p.back)>.17*_dot(p.back,p.back)
    member=(label==role)&moving&(np.abs(z/p.depth-1.)<.055)
    visible=(label!=4)&((z>=p.depth*1.012)|member|((label!=role)&(z>=.989*p.depth)))
    # Existing foreground colour is left in place unless it is an inner
    # finger edge or part of the thin contour absorbed into the new stroke.
    cross_depth=arc.d[hand.rows[0]]+hand.sign*c
    offset=(s-end)*r
    band=sample(connected)
    slope=sample(np.gradient(hand.back+connected/metre,t))
    contour=(band-offset)/np.hypot(1.,np.clip(slope*r,-3.,3.))
    base=band.copy()
    # A trailing sleeve can lag a foreshortened wrist by a palm width.
    # A common origin would then extend both auxiliary strokes at their
    # full width before that origin, making a square cuff and hooked tips.
    # Measure lag beyond the existing wrist band, in physical pixels.
    lag=(paths[1].root-hand.back[hand.wrist])*metre[hand.wrist]-connected[hand.wrist]
    local=float(_flat((lag-.5*w)/(.5*w)))
    for index,flow in enumerate(paths):
        pickup=None
        if index and local>0.:
            pickup=local*np.maximum(0.,flow.root-end)
        dist=_sweep_distance(flow,s,c,r,look['sharpness'],pickup)
        contour=np.maximum(contour,dist)
        base=np.maximum(base,_sweep_distance(flow,end,c,r,look['sharpness'],pickup))
    contour=np.minimum(contour,(clear-s)*r)
    strength=_flat(base/max(.6,1.62*scale))
    width=end-start
    rim=np.minimum(width*.39,3.15*scale/r)
    rear=visible&((offset>=-1.1*scale)|member)&(s>=end-rim)&(strength>.0001)
    coverage=np.where(rear,_sat(contour+.5)*strength,0.)
    X,Y,bridge=_join_fingers(src,p,arc,hand,field,s,c,r,start,end)
    bridge*=visible&((label!=role)|member)
    strength_px=np.maximum(coverage,bridge)
    chosen=(strength_px>.0001)&(strength_px*(1.+p.power)>priority[y,x])
    if not chosen.any():
        return False
    X=X.astype('f')
    Y=Y.astype('f')
    amount=np.zeros_like(coverage)
    j=np.flatnonzero(chosen&(coverage>0.))
    if len(j):
        # The angular stroke changes support only. Pigment stays on the
        # measured rear surface of the same transverse row, even at a cuff.
        span=np.maximum(connected/metre,far-hand.back)
        tip=_wetted_edge(arc,hand,t,span,room-hand.back)
        a,b,ok,q=_pigment(src,arc,tip,p,role,s[j],cross_depth[j],end[j],width[j],
                          np.maximum(.01,sample(span)[j]),r[j],rim[j])
        X[j[ok]]=a[ok]
        Y[j[ok]]=b[ok]
        amount[j]=q
        strength_px[j[~ok]]=bridge[j[~ok]]
        chosen[j[~ok]]&=bridge[j[~ok]]>.0001
    if not chosen.any():
        return False
    i,k=x[chosen],y[chosen]
    h,screen_width=out.shape[:2]
    warp[k,i,0]=(X[chosen]+.5)/screen_width
    warp[k,i,1]=1.-(Y[chosen]+.5)/h
    warp[k,i,2]=1.
    warp[k,i,3]=strength_px[chosen]
    priority[k,i]=(1.+p.power)*strength_px[chosen]
    if look['tint']>0.:
        _over(out,i,k,np.asarray(look['dye'],'f'),
              look['tint']*strength_px[chosen]*amount[chosen]**1.3)
    if decor is None:
        return True
    ink=np.asarray(look['ink'],'f')
    light=np.asarray(look['edge'],'f')
    pen=min(1.25,look['line']*.29)*scale
    outline=_sat(.5+.5*pen-np.abs(contour-.2*pen))
    outline*=rear*strength*_sat(look['density']*5.)*_sat(pen)
    _over(decor,x,y,ink,.68*outline)
    for index,flow in enumerate(paths):
        point=flow.root+flow.distance
        gain=(1.,.70,.48)[index]
        variation=(_stable(p.key^(look['seed']+67*index))-.5)*look['scatter']
        length=flow.distance*(.16+.10*variation)
        tline=_sat((s-point+.32*length)/max(.1,1.32*length))
        norm=np.abs(c-flow.centre-flow.bend)
        taper=(4.*tline*(1.-tline))**look['sharpness']*(1.-.73*tline)
        pressure=scale*look['line']*(.44+.16*variation)*gain*taper
        opacity=visible*gain*_sat(look['density']*3.1)*strength
        _over(decor,x,y,ink,opacity*_sat(.5+.5*pressure-norm)*_sat(pressure))
        if look['accent']:
            side=norm-1.38*scale
            _over(decor,x,y,light,opacity*_sat(.5+.22*pressure-np.abs(side))*_sat(pressure)*look['accent']*.73)
    return True

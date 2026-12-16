# SPDX-License-Identifier: GPL-3.0-or-later
"""Draw cel silhouettes and tapered accents in camera pixels from unmodified input frames."""
import math

import numpy as np

ROLES = ('SCENE', 'CHARACTER', 'OBJECT')
ID = {name:i+1 for i,name in enumerate(ROLES)}


def length(v):
    return np.hypot(v[...,0],v[...,1])


def unit(v):
    return v / np.maximum(.0001,length(v))[...,None]


def normal(v):
    return np.stack((-v[...,1],v[...,0]),axis=-1)


def at(p,h,w):
    x,y=np.rint(p).astype(np.int32).T
    inside=(x>=0)&(x<w)&(y>=0)&(y<h)
    return y.clip(0,h-1),x.clip(0,w-1),inside


def classify(raw,roles,protected,protect_materials,*,restricted=False):
    """Map cryptomatte hash bits to compact role labels without hashing pixels as floats."""
    keys=[0]; tags=[0]
    for key,name in raw['objects'].items():
        keys.append(key)
        # A renderer-only instance is not part of an explicit list of named emitters.
        role=roles.get(name,'OFF' if restricted else 'OBJECT')
        tags.append(4 if name in protected else ID.get(role,0))
    keys=np.array(keys,dtype=np.uint32)
    order=keys.argsort()
    obj=raw['obj']
    entry=order[np.minimum(np.searchsorted(keys[order],obj),len(keys)-1)]
    role=np.array(tags,dtype=np.uint8)[entry]
    role[keys[entry]!=obj]=0
    guard=[k for k,n in raw['materials'].items() if n in protect_materials]
    if guard:
        role[np.isin(raw['mat'],np.asarray(guard,dtype=np.uint32))]=4
    raw['role']=role
    return raw


def vec_size(frame):
    return length(frame['vector'][...,:2])


def _splitmix(x):
    u=x.astype(np.uint32)
    u=(u^(u>>16))*np.uint32(0x7feb352d)
    u=(u^(u>>15))*np.uint32(0x846ca68b)
    return ((u^(u>>16))&0xffffff).astype('f')/16777216.


def _thin(points, salience, cell):
    """One representative per screen bin, favor well-covered, high-energy edges."""
    cell=max(float(cell),1.)
    ij=np.floor(points/cell).astype(np.int64)
    k=(ij[:,1]<<32)+ij[:,0]
    order=np.lexsort((-salience,k))
    return order[np.r_[True,np.diff(k[order])!=0]] if order.size else order


def select(frame,idx,look,factor,stopped=False):
    h,w=frame['role'].shape
    scale=h/540.
    flow=frame['vector'][...,:2]
    speed=length(flow)
    # Sensitivity is in pixels at 540 lines and 24 fps.
    minimum=look['threshold']*scale/factor
    good=(frame['role']==idx)&(frame['coverage']>.52)&(speed>max(.35,minimum))
    if stopped:
        good &= length(frame['vector'][...,2:])<=max(.35,minimum)
    if not good.any():
        return None
    # Select edges, including material transitions on moving backgrounds and spinning surfaces.
    # Interior of a continuously moving character stays intact.
    kind=frame['role'] if idx==2 else frame['mat']
    boundary=np.zeros_like(good)
    for axis in (0,1):
        for d in (-1,1):
            boundary |= (kind!=np.roll(kind,d,axis)) | ~np.roll(good,d,axis)
    yy,xx=np.where(good & boundary)
    if not yy.size:
        return None
    p=np.stack([xx,yy],axis=-1).astype('f')
    v=flow[yy,xx]
    mag=length(v)
    direction=unit(v)
    # The tap toward the old position must exit the moving island.
    by,bx,valid=at(p+direction*1.55,h,w)
    # A masked eye, a slow patch and an antialiased seam are not exterior silhouettes.
    labels=frame['role']
    oy,ox,ok=at(p+direction*max(2.5,6*scale),h,w)
    def exterior(y,x):
        return ((labels[y,x]!=idx)&(labels[y,x]!=4)) | (
            (frame['depth'][y,x]>frame['depth'][yy,xx]*1.025)&
            (length(flow[y,x]-v)>.6*mag+1)&(labels[y,x]!=4))
    rear=exterior(by,bx)&exterior(oy,ox)&ok
    material=(kind[yy,xx]!=kind[by,bx]) & (labels[by,bx]==idx) & (labels[oy,ox]==idx)
    iy,ix,_=at(p-direction*(1.65+scale),h,w)
    usable=valid & (rear | (material & (idx!=2))) & good[iy,ix]
    if not usable.any():
        return None
    yy,xx,p,v,direction,mag,rear=[a[usable] for a in (yy,xx,p,v,direction,mag,rear)]
    response=np.clip((mag*factor/scale-look['threshold'])/look['ramp'],0,1)**look['curve']
    # Sample the same moving region inside the painted outline. No cloning of older poses.
    inset=np.minimum(8.5*scale,mag*.32)
    iy,ix,_=at(p-direction*inset[:,None],h,w)
    same=(frame['role'][iy,ix]==idx)&(length(flow[iy,ix]-v)<mag*.45+1)
    ty,tx,_=at(p-direction*1.55,h,w)
    sy,sx=np.where(same,iy,ty),np.where(same,ix,tx)
    inside=frame['color'][sy,sx]
    colors=(inside[:,:3]/np.maximum(inside[:,3:4],.08)).clip(0,8)
    if look['brush']=='SAKUGA':
        # A thin ink contour must not turn into a broad black fill. Choose a coherent
        # same-motion interior patch, not the mean of the artwork and its background.
        best=np.full(len(p),1.e6,'f')
        for angle in (0.,-.67,.67,-1.05,1.05):
            inward=-direction*math.cos(angle)+normal(direction)*math.sin(angle)
            samples=[]; valid=[]
            for reach,side in ((10.,0.),(13.,-3.),(13.,3.),(16.,0.),(18.,-3.),(18.,3.)):
                yi,xi,on=at(p+scale*(inward*reach+normal(inward)*side),h,w)
                rgba=frame['color'][yi,xi]
                samples.append(rgba[:,:3]/np.maximum(rgba[:,3:],.08))
                valid.append(on & good[yi,xi] & (length(flow[yi,xi]-v)<mag*.48+1))
            valid=np.stack(valid,1)
            count=valid.sum(axis=1)
            patches=np.stack(samples,axis=1).clip(0,8)
            mean=(patches*valid[...,None]).sum(axis=1)/np.maximum(1,count)[:,None]
            variance=(((patches-mean[:,None,:])**2)*valid[...,None]).sum(axis=(1,2))
            score=variance+(6-count)*.2+abs(angle)*.004
            use=(count>=4)&(score<best)
            colors[use]=mean[use]
            best[use]=score[use]
    z=frame['depth'][ty,tx]
    # For a rotation the camera-origin dot product changes rapidly. Anchor patterns on
    # each cluster of like-moving geometry. Translation and scale do not hash the frame.
    across=np.sum((p-np.array([w*.5,h*.5],dtype='f'))*normal(direction),axis=-1)/scale
    phase=float(look['seed']%10000)*1.731
    band=across*(.062 if look['brush']=='SAKUGA' else .126)+phase
    pattern=.5+(.29*np.cos(band)+.14*np.sin(2.71*band)+.07*np.cos(5.4*band))*look['scatter']
    return dict(p=p,v=v,z=z,color=colors,rear=rear,energy=response,across=across,
                pattern=pattern,id=frame['obj'][yy,xx],inset=inset)


def _track(data,history,count,frame_scale):
    """Follow XY through prior frames. Forward consistency and local direction stop old arcs."""
    p=data['p']
    h,w=history[0]['depth'].shape
    v=data['v']
    pts=[p,p+v]
    alive=np.ones(len(v),bool)
    for i in range(1,min(len(history),count)):
        prev=history[i]
        # Erode the crossing test towards the subject, so a one-pixel matte rim is not a cut.
        y,x,on=at(pts[-1]-unit(v)*max(1.,1.6*frame_scale),h,w)
        flow=prev['vector'][y,x]
        back=flow[:,:2]
        speed=length(v)
        same=(prev['obj'][y,x]==data['id']) | (prev['role'][y,x]==data['role'])
        alive &= on & same & (prev['role'][y,x]!=4)
        alive &= length(flow[:,2:]+v)<np.maximum(3*frame_scale,.25*speed)
        alive &= (length(back)>np.maximum(.8*frame_scale,.10*speed))
        alive &= (np.sum(unit(v)*unit(back),axis=1)>.03)
        if not alive.any():
            break
        v=np.where(alive[:,None],back,0)
        pts.append(pts[-1]+v)
    return np.stack(pts,axis=1)


def _path(points,t):
    """Piecewise Hermite, fixed endpoints. Do not invent positions beyond observed history."""
    n=points.shape[1]-1
    t=np.minimum(np.maximum(0,t),float(n))
    i=np.minimum(t.astype('i'),n-1)
    b=np.arange(len(points))
    u=(t-i)[:,None]
    a=points[b,i];c=points[b,i+1]
    v=c-a
    before=np.where((i==0)[:,None],v,a-points[b,np.maximum(0,i-1)])
    after=np.where((i+1>=n)[:,None],v,points[b,np.minimum(i+2,n)]-c)
    tang0=unit(v+before)*length(v)[:,None]
    tang1=unit(v+after)*length(v)[:,None]
    return a+(u*u*(3-2*u))*(c-a)+u*(1-u)*((1-u)*tang0-u*tang1)


def _raster(target,depth,labels,source,idx,points,production,colors,act,widths,look,layer,
            start=0.,end=1.,side=0.,age=0.,seed=None):
    """Antialiased strips via dominant-axis scan conversion. Winner is geometric coverage,
    never a recursive blend of exposure samples. Target is writable premultiplied RGBA."""
    h,w=depth.shape
    size=h/540.
    strengths=np.asarray(act,dtype='f')
    total=len(points)
    if total==0 or strengths.max()<=0:
        return
    if total >= (1<<21):
        raise ValueError('笔触过多，缩小作用范围或降低线密度')
    owner=np.zeros(h*w,np.uint32)
    last=None
    nsegments=(points.shape[1]-1)*4
    v0=unit(points[:,1]-points[:,0])
    offset=normal(v0)*np.broadcast_to(side,(total,))[:,None]
    minz=source['z']*(.997 if idx==1 else .998)
    # Parameterize pen pressure by arc length, including at the start cap.
    lengths=np.concatenate([np.zeros((total,1),'f'),np.cumsum(length(np.diff(points,axis=1)),axis=1)],axis=1)
    def arc(t):
        t=np.clip(t,0,points.shape[1]-1)
        k=np.minimum(t.astype('i'),points.shape[1]-2)
        row=np.arange(total)
        return lengths[row,k]+(lengths[row,k+1]-lengths[row,k])*(t-k)
    entry_arc=arc(production*start)
    run=np.maximum(.01,arc(production*end)-entry_arc)
    if layer=='shape':
        run+=np.minimum(source['inset'],size*5.6)
    last_arc=np.zeros(total,'f')
    # Work on short independent segments, using constant arc-time for exact turn points.
    for seg in range(nsegments+1):
        progress=seg/nsegments
        t=start+(end-start)*progress
        now=_path(points,production*t)+offset
        if layer=='shape' and seg==0:
            now=now-v0*np.minimum(source['inset'],size*5.6)[:,None]
        if last is None:
            last=now
            continue
        this_arc=arc(production*t)-entry_arc
        if layer=='shape':
            this_arc+=np.minimum(source['inset'],size*5.6)
        delta=now-last
        axis=(np.abs(delta[:,1])>np.abs(delta[:,0])).astype('i')
        ar=np.arange(total)
        major=delta[ar,axis]
        segsize=np.abs(major)
        step=np.ceil(segsize+1).astype('i')
        valid=(segsize>.03)&(strengths>.004)
        step[~valid]=0
        step=np.minimum(step,2*max(w,h))
        sel=np.repeat(ar,step)
        if not len(sel):
            last_arc=this_arc
            last=now
            continue
        base=last[ar,axis]
        absc=np.ceil(base[sel]*np.sign(major[sel])-.49)+(np.arange(len(sel))-np.repeat(np.cumsum(step)-step,step))
        absc*=np.sign(major[sel])
        t_local=(absc-base[sel])/major[sel]
        along=last_arc[sel]+t_local.clip(0,1)*(this_arc[sel]-last_arc[sel])
        q=(along/run[sel]).clip(0,1)
        last_arc=this_arc
        if layer=='shape':
            cap=np.sqrt((along/np.maximum(1.,widths[sel]*.88)).clip(0,1))
            taper=np.minimum(cap,(1.-q**1.4)**(.45+look['sharpness']))
            fades=(1.-q**2.6)
        else:
            taper=np.maximum(0,np.sin(np.pi*q))**(.33+.5*look['sharpness'])
            fades=1.-q**5
        radius=np.maximum(.02,.5*widths[sel]*taper)
        slope=delta[sel,1-axis[sel]]/major[sel]
        center=last[sel,1-axis[sel]]+(absc-base[sel])*slope
        norm=np.sqrt(1+slope*slope)
        low=np.ceil(center-(radius+.52)*norm).astype('i')
        cnt=np.maximum(0,np.floor(center+(radius+.52)*norm).astype('i')-low+1)
        cnt[t_local*segsize[sel]>segsize[sel]+.55]=0
        col=np.repeat(np.arange(len(sel)),cnt)
        rid=sel[col]
        tick=low[col]+np.arange(len(col))-np.repeat(np.cumsum(cnt)-cnt,cnt)
        m=absc[col].astype('i')
        x=np.where(axis[rid],tick,m);y=np.where(axis[rid],m,tick)
        ok=(x>=0)&(y>=0)&(x<w)&(y<h)
        col,rid,tick,x,y=[it[ok] for it in (col,rid,tick,x,y)]
        mask=(depth[y,x]>=minz[rid])
        # A moving background may not paint across a tracked subject.
        if idx==1:
            mask &= (labels[y,x]<=1)
        shade=(radius[col]+.50-np.abs(center[col]-tick)/norm[col]).clip(0,1)
        # Blend through the rear rim only. An interior mark must originate on a true
        # moving material boundary. A gated region never becomes its own emitter.
        behind=(x-source['p'][rid,0])*v0[rid,0]+(y-source['p'][rid,1])*v0[rid,1]
        rim=max(1.,5.5*size)
        fade=np.minimum(1.,np.maximum(0.,(behind+rim)/(rim+.1)))
        if idx!=1:
            home=(labels[y,x]==idx)&source['rear'][rid]
            visible=(behind<=1.65*size)&(behind>=-rim)
            mask &= (~home)|visible|(depth[y,x]>source['z'][rid]*1.025)
            if layer!='shape':
                mask &= ~home
            if idx==2:
                mask &= labels[y,x]!=4
        else:
            fade=np.clip((behind+rim*.12)/rim,0,1)
        alpha=(shade*strengths[rid]*fades[col]*fade).clip(0,1)
        if age and look['stop']=='BREAK':
            hashval=_splitmix((x//max(1,round(4*size))+113*(y//max(1,round(size)))+look['seed']))
            mask &= hashval>age
        rank=(np.round(alpha*2047).astype(np.uint32)<<21) | rid.astype(np.uint32)
        np.maximum.at(owner,(y*w+x)[mask],rank[mask])
        last=now
    pix=np.flatnonzero(owner>>21)
    a=(owner[pix]>>21).astype('f')[:,None]/2047
    result=target.reshape(-1,4)
    rgb=colors[owner[pix]&((1<<21)-1)]
    result[pix,:3]=result[pix,:3]*(1-a)+rgb*a
    result[pix,3:]=result[pix,3:]*(1-a)+a


def _subset(data,indices):
    return {key:val[indices] for key,val in data.items() if isinstance(val,np.ndarray)}


def strokes(out,current,history,idx,look,factor,age=0.,since=()):
    if idx==ID['CHARACTER']:
        from .motion_gestures import gestures
        return gestures(out,current,history,idx,look,factor,age,since)
    size=out.shape[0]/540.
    data=select(history[0],idx,look,factor,bool(age))
    if data is None:
        return 0
    if age:
        # A second stroke after an arrest must not inherit a fading old direction.
        h,w=current['depth'].shape
        y,x,on=at(data['p']-unit(data['v'])*max(2,2*size),h,w)
        # Reject the earlier stop if this surface left, started moving or was
        # occluded at any point in the interval, even if it came back here.
        held=on.copy()
        threshold=max(.35,look['threshold']*size/factor)
        for sample in since:
            held &= (sample['role'][y,x]==idx) & (sample['obj'][y,x]==data['id'])
            held &= length(sample['vector'][y,x,:2])<=threshold
        if not held.any():
            return 0
        data=_subset(data,held)
    data['role']=idx
    pts=_track(data,history,math.ceil(look['length']*1.4),size)
    total=0
    power=look['strength']*(1-age)
    life=(1-age) if look['stop']=='SHRINK' else 1
    brush=look['brush']
    def solid(color,n):
        return np.tile(np.array(color,dtype='f'),(n,1))
    def draw(sub,dist,rgb,alpha,width,layer,**kwargs):
        _raster(out,current['depth'],current['role'],_subset(data,sub),idx,pts[sub],
                dist*life,rgb,alpha*power,width*size,look,layer,age=age,**kwargs)
    # Bristles begin at the rear outline and reach back to a measured earlier pose.
    if look['fill']>0:
        active=np.flatnonzero(data['rear'])
        if idx==1:
            active=np.flatnonzero(data['energy']>.05)
        if active.size:
            take=_thin(data['p'][active],data['energy'][active],size*(3 if idx!=1 else 5))
            pick=active[take]
            amp=data['energy'][pick]
            mix=data['pattern'][pick]
            dist=look['length']*(.30+.70*amp)*(.32+.68*mix)
            color=data['color'][pick]
            tint=solid(look['dye'],len(pick))
            color=color*(1-look['tint'])+tint*look['tint']
            width=look['width']*(.45+.55*amp)*(.75+.5*mix)
            if brush=='SAKUGA':
                # Stagger broad strokes and thin slashes inside the same measured space.
                dist*=.68+np.floor(mix*3)*.23
                width*=1.15
            elif brush=='NEON':
                hot=(np.sin(data['across'][pick]*.275)>.58)
                color[hot]=color[hot]*.32+np.array(look['ink'])*.68
                dist[hot]*=1.19
            draw(pick,dist,color,amp*look['fill'],width,'shape')
            total+=len(pick)
    if look['density']>0 and look['line']>0:
        pick=_thin(data['p'],data['energy']*(.5+data['pattern']),size*16/float(look['density']))
        amp=data['energy'][pick]
        phase=data['across'][pick]/max(4,16/float(look['density']))
        rand=_splitmix(np.floor(phase).astype(np.int64)+look['seed'])
        dist=look['length']*(.54+.65*amp)*(.92+look['scatter']*(rand-.45))
        width=look['line']*(.55+amp*.63)*(1.25+look['scatter']*(rand-.5))
        rgb=solid(look['ink'],len(pick))
        white=solid(look['edge'],len(pick))
        accent=amp*look['accent']
        side=np.where(rand>.5,1.,-1.)*size
        if brush=='MANGA':
            # A white knockout sits below each key line. Satellite strokes have independent tapers.
            if look['accent']>0:
                draw(pick,dist,white,accent,width*2.1,'ink',start=.013)
            draw(pick,dist,rgb,amp,width,'ink',start=.018)
            draw(pick,dist*(.77+rand*.32),rgb,amp*.88,width*.41,'ink',start=.15,
                 side=side*(width+1.95))
            draw(pick,dist*.74,rgb,amp*.76,width*.24,'ink',start=.26,
                 side=side*(width+4.6))
        elif brush=='NEON':
            if look['accent']>0:
                draw(pick,dist,solid(look['dye'],len(pick)),accent*.83,width*2.9,'ink',
                     start=.01,side=side*width)
                draw(pick,dist*.83,white,accent,width*.68,'ink',start=.1,side=side*width*2.65)
            draw(pick,dist,rgb,amp,width,'ink',start=.026)
        elif brush=='SAKUGA':
            draw(pick,dist,rgb,amp*.85,width,'ink',start=.05)
            if look['accent']>0:
                draw(pick,dist*.79,white,accent,width*1.72,'ink',start=.14,side=side*5)
        else:
            draw(pick,dist,rgb,amp*.9,width,'ink',start=.037)
            if look['accent']>0:
                draw(pick,dist*.66,white,accent,width*.68,'ink',start=.03,side=side*3.3)
        total+=len(pick)
    return total


def hold_ink(out,frame,idx,amount):
    """Keep the original darker color under the current class. Never extend its matte."""
    mask=(frame['role']==idx)&(out[...,3]>0)&(frame['color'][...,3]>.001)
    if not mask.any():
        return
    src=frame['color'][mask]
    ink=out[mask]
    # Darken for premultiplied input, encoded in the overlay consumed by Alpha Over.
    dark=np.minimum(ink[:,:3],src[:,:3]*(ink[:,3:]/src[:,3:]))
    coverage=frame['coverage'][mask,None].clip(0,1)*amount
    out[mask,:3]=ink[:,:3]+(dark-ink[:,:3])*coverage


def paint(history,settings,fps=24,*,warp=None):
    stretch=False
    if warp is not None:
        from . import motion_stretch
        stretch=motion_stretch.enabled(settings)
    current=history[0]
    out=np.zeros_like(current['color'])
    info={}
    for name,idx in ID.items():
        style=settings[name]
        if not style['enabled'] or not style['strength']:
            continue
        total=0
        ages=style['duration'] if style['stop']!='CUT' else 0
        for i in reversed(range(min(ages+1,len(history)))):
            if stretch and name=='CHARACTER':
                total+=motion_stretch.draw(out,warp,current,history[i:],idx,style,fps/24,i/(ages+1),history[:i])
            else:
                total+=strokes(out,current,history[i:],idx,style,fps/24,i/(ages+1),history[:i])
        if total and style.get('ink_hold',0):
            hold_ink(out,current,idx,style['ink_hold'])
        info[name]=total
    return out,info

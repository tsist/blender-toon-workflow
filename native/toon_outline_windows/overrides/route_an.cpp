// SPDX-License-Identifier: GPL-3.0-or-later
// Perspective only. Retain NumPy's original computation whenever the sign
// is ambiguous. No mutable state, no camera history and no Blender pointers.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <emmintrin.h>
namespace an {
using I=std::int64_t; using U=std::uint8_t; using J=std::int32_t;
struct Job {
    I nt,nf,ne;
    const double *eye,*tn,*tc,*fn,*fc;
    const J *support;
    const I *incidence,*count;
    const U *smooth,*mark;
    U *tri,*face,*silhouette,*kind;
};
static_assert(sizeof(Job)==17*8);
inline bool stopped(const std::atomic<bool>* c) noexcept {
    return c && c->load(std::memory_order_relaxed);
}
inline bool side(I size,const double* normals,const double* centers,const double* eye,U* output,
                 const std::atomic<bool>* cancel) noexcept {
    for (I i=0;i<size;++i) {
        if (!(i%2048) && stopped(cancel))return false;
        const double* n=normals+3*i;
        const double* p=centers+3*i;
        if (!(std::abs(n[0])<1.e50 && std::abs(n[1])<1.e50 && std::abs(n[2])<1.e50 &&
              std::abs(p[0])<1.e50 && std::abs(p[1])<1.e50 && std::abs(p[2])<1.e50))return false;
        const double a=n[0]*(eye[0]-p[0]), b=n[1]*(eye[1]-p[1]), c=n[2]*(eye[2]-p[2]);
        const double d=(a+b)+c;
        const double sum=std::abs(a)+std::abs(b)+std::abs(c);
        // Generous enclosure for alternate sum orders and fused multiply
        // adds. Reject unstable signs and any out-of-range arithmetic.
        if (!(sum<1.e200 && std::abs(d)>1.e-190+sum*1.e-12))return false;
        output[i]=d>=0.;
    }
    return true;
}
}
extern "C" __declspec(dllexport) int toon_route_an(const an::Job* o,const std::atomic<bool>* cancel) noexcept {
    using namespace an;
    if(!o || stopped(cancel) || (_mm_getcsr()&0x7f80u)!=0x1f80u)return 0;
    const auto& x=*o;
    if(x.nt<=0 || x.nt>2000000 || x.nf<=0 || x.nf>2000000 || x.ne<=0 || x.ne>2000000 ||
       !x.eye || !x.tn || !x.tc || !x.fn || !x.fc || !x.support || !x.incidence || !x.count ||
       !x.smooth || !x.mark || !x.tri || !x.face || !x.silhouette || !x.kind)return 0;
    for(int k=0;k<3;++k)if(!(std::abs(x.eye[k])<1.e50))return 0;
    if(!side(x.nt,x.tn,x.tc,x.eye,x.tri,cancel) || !side(x.nf,x.fn,x.fc,x.eye,x.face,cancel)) return 0;
    for(I i=0;i<x.ne;++i){
        if(!(i%2048) && stopped(cancel))return 0;
        const J a=std::max(0,x.support[2*i]),b=std::max(0,x.support[2*i+1]);
        if(a>=x.nt || b>=x.nt)return 0;
        const bool outline=x.incidence[i]==2 && x.tri[a]!=x.tri[b];
        x.silhouette[i]=outline;
        x.kind[i]=x.mark[i]?4:outline?1:x.count[i]<=1?2:x.smooth[i]?3:0;
    }
    return !stopped(cancel);
}

// SPDX-License-Identifier: GPL-3.0-or-later
// Current detached request only. No retained input pointers, no heap storage.
#include <atomic>
#include <algorithm>
#include <cstdint>
#include <cstring>
namespace {
using I=std::int64_t;
using U=std::uint8_t;
struct Mesh { const std::int32_t* edges; I count,real,n; };
struct Block { const I* pairs; const I* original; I mesh,count; };
struct Row { I block,source,vfirst,vlast,hfirst,hlast; };
struct Residual { I source,kind; double lo,hi; };
struct Lane {
    const double* spans;
    const U* groups;
    const Residual* residual;
    I count,extra;
};
struct Sink { I* keys; I* categories; double* spans; I rows; };
struct Scene {
    const Mesh* meshes; const Block* blocks; const unsigned char* raw;
    I nmesh,nblock,nrow;
    Lane channels[2];
    Sink out;
};
static_assert(sizeof(Row)==48 && sizeof(Residual)==32 && sizeof(Scene)==160);
bool stop(const std::atomic<bool>* token) noexcept {
    return token && token->load(std::memory_order_relaxed);
}
bool ordered(const Mesh& m,const std::atomic<bool>* token) noexcept {
    if (m.count<0 || m.real<0 || m.real>m.count || (m.count && !m.edges) ||
        m.count>2000000 || m.n<0 || m.n>2000000) return false;
    // _mesh_topology creates these diagonals in strict (min, max) order.
    // Prove this on the current column, including diagonals outside the view.
    I x=-1,y=-1;
    for(I i=m.real;i<m.count;++i) {
        if (!(i%2048) && stop(token)) return false;
        const I a=m.edges[2*i], b=m.edges[2*i+1];
        if (a<0 || b<a || b>=m.n || a<x || (a==x && b<=y)) return false;
        x=a; y=b;
    }
    return true;
}
I find(const Mesh& m,I a,I b) noexcept {
    if(a>b)std::swap(a,b);
    I l=m.real,h=m.count;
    while(l<h){
        const I mid=l+(h-l)/2;
        const I x=m.edges[2*mid],y=m.edges[2*mid+1];
        if(x<a || (x==a && y<b)) l=mid+1;
        else h=mid;
    }
    return l;
}
struct Writer {
    I i,end,seen=0,extra=0;
    bool put(const Sink& out,I mesh,I edge,bool flip,I cat,double lo,double hi) noexcept {
        if(i>=end || cat<0 || cat>=4)return false;
        out.keys[i*2]=mesh; out.keys[i*2+1]=edge;
        out.categories[i]=cat;
        out.spans[i*2]=flip?1.-hi:lo;
        out.spans[i*2+1]=flip?1.-lo:hi;
        ++i;
        return true;
    }
    bool emit(const Lane& lane,const Sink& out,bool hidden,I first,I last,I index,I mesh,I edge,bool flip,
              const std::atomic<bool>* token) noexcept {
        if(first==last)first=last=seen;
        if(first!=seen || last<first || last>lane.count)return false;
        for (;seen<last;++seen){
            if(!(seen%2048) && stop(token))return false;
            const I k=lane.groups[seen];
            if(!put(out,mesh,edge,flip,hidden?(k==1?3:2):k,lane.spans[2*seen],lane.spans[2*seen+1]))return false;
        }
        // Stable merge: the adapter puts all native intervals before exact
        // residuals on the same source. Walk each ordered list just once.
        while(extra<lane.extra && lane.residual[extra].source==index){
            if(!(extra%1024) && stop(token))return false;
            auto& v=lane.residual[extra++];
            if(!put(out,mesh,edge,flip,v.kind,v.lo,v.hi))return false;
        }
        return true;
    }
};
}
extern "C" __declspec(dllexport) int toon_rows_am(const Scene* p,const std::atomic<bool>* token) noexcept {
    if(!p || !p->raw || !p->blocks || !p->meshes || p->nrow<1 || p->nrow>262144 ||
       p->nmesh<1 || p->nmesh>128 || p->nblock<1 || p->nblock>256 ||
       !p->out.keys || !p->out.categories || !p->out.spans || stop(token))return 0;
    for (auto& lane:p->channels) {
        if(lane.count<0 || lane.count>262144 || lane.extra<0 || lane.extra>65536 ||
           (lane.count && (!lane.groups || !lane.spans)) || (lane.extra && !lane.residual))return 0;
    }
    auto& v=p->channels[0]; auto& h=p->channels[1];
    const I visible=v.count+v.extra;
    if (p->out.rows!=visible+h.count+h.extra || p->out.rows>262144)return 0;
    for(I j=0;j<p->nmesh;++j)if(!ordered(p->meshes[j],token))return 0;
    Writer front{0,visible},back{visible,p->out.rows};
    for(I i=0;i<p->nrow;++i){
        if(!(i%1024) && stop(token))return 0;
        Row row;
        std::memcpy(&row,p->raw+144*i,sizeof(row));
        if(row.block<0 || row.block>=p->nblock)return 0;
        const auto& block=p->blocks[row.block];
        if(block.mesh<0 || block.mesh>=p->nmesh || !block.pairs || !block.original ||
           block.count>2000000 || row.source<0 || row.source>=block.count)return 0;
        const auto& m=p->meshes[block.mesh];
        I a=block.pairs[2*row.source], b=block.pairs[2*row.source+1];
        if(a<0 || b<0 || a>=m.n || b>=m.n)return 0;
        I edge=block.original[row.source];
        if(edge<0)edge=find(m,a,b);
        if(edge>=m.count)return 0;
        const I x=m.edges[2*edge],y=m.edges[2*edge+1];
        const bool flip=!(a==x && b==y);
        if(flip && !(a==y && b==x))return 0;
        if(!front.emit(v,p->out,false,row.vfirst,row.vlast,i,block.mesh,edge,flip,token) ||
           !back.emit(h,p->out,true,row.hfirst,row.hlast,i,block.mesh,edge,flip,token))return 0;
    }
    return front.i==visible && back.i==p->out.rows && !stop(token);
}

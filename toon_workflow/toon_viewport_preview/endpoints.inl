// SPDX-License-Identifier: GPL-3.0-or-later
#define EXPORT extern "C" __declspec(dllexport)
struct Chords {
    const void *ids,*edges,*verts;
    const double* mvp;
    I n,ne,nv,iw,ew,vw,width,height;
    I *pairs;
    double *world,*clip,*pixel,*w,*near_z,*legacy;
};
EXPORT int tape_version() noexcept {return sizeof(Chords);}
EXPORT I tape_replay() noexcept {return replay.load();}
EXPORT I tape_size() noexcept {std::lock_guard lock(gate);return retained;}
EXPORT void tape_clear() noexcept {
    std::lock_guard lock(gate);
    catalog.fill(nullptr);retained=0;
}
EXPORT int tape_normals(const double* tri,I n,const double* face,I k,double* facing,double* ff,Byte* valid) noexcept {
    if(n<0||k<0||n>1048576||k>1048576)return 0;
    for(I i=0;i<n;i++){
        auto p=tri+3*i;
        if(!std::isfinite(p[0])||!std::isfinite(p[1]))return 0;
        facing[i]=p[2];
    }
    for(I i=0;i<k;i++){
        auto p=face+3*i;
        const double sum=(p[0]*p[0]+p[1]*p[1])+p[2]*p[2];
        if(!std::isfinite(sum))return 0;
        valid[i]=sum>0;ff[i]=p[2];
    }
    return 1;
}
// mode 0 emits the raw homogeneous and metric domains. Mode 1 proves equality
// against the brush inputs without hashing floating-point data or allocating.
EXPORT int tape_endpoints(const Chords* job,int check) noexcept {
    if(!job||std::fegetround()!=FE_TONEAREST||(_mm_getcsr()&0x6000))return 0;
    const auto& q=*job;
    if(q.n<1 || q.n>262144 || q.ne<=0 || q.ne>4194304 || q.nv<=0 || q.nv>4194304 ||
       q.width<=0 || q.height<=0 || q.width>1000000 || q.height>1000000 ||
       (q.iw!=4&&q.iw!=8)||(q.ew!=4&&q.ew!=8)||(q.vw!=4&&q.vw!=8))return 0;
    for(I j=0;j<q.n;j++){
        auto edge=index_at(q.ids,q.iw,j);
        if(edge<0 || edge>=q.ne)return 0;
        for(int end=0;end<2;end++){
            I i=j*2+end,v=index_at(q.edges,q.ew,edge*2+end);
            if(v<0 || v>=q.nv)return 0;
            double xyz[3];
            for(int k=0;k<3;k++){
                xyz[k]=q.vw==4?static_cast<const float*>(q.verts)[v*3+k]:static_cast<const double*>(q.verts)[v*3+k];
            }
            if(check){
                if(q.pairs[i]!=v || std::memcmp(xyz,q.world+3*i,24)!=0)return 0;
                continue;
            }
            q.pairs[i]=v;
            std::memcpy(q.world+3*i,xyz,24);
            double* c=q.clip+i*4;
            for(int k=0;k<4;k++){
                c[k]=transformed(xyz,q.mvp+4*k);
                if(!std::isfinite(c[k]))return 0;
            }
            const double near_value=c[2]+c[3];
            // The original viewport-chain fallback alone knows the continued
            // metric for near-plane crossings. Never publish partial tape.
            if(!(near_value>=0. && c[3]>0. && std::isfinite(near_value)))return 0;
            q.w[i]=c[3];q.near_z[i]=near_value;
            for(int k=0;k<2;k++){
                double ndc=c[k]/c[3], dimension=double(k?q.height:q.width);
                q.pixel[2*i+k]=((ndc+1.)*dimension)*0.5;
                q.legacy[2*i+k]=(ndc*dimension)*0.5;
                if(!std::isfinite(q.pixel[2*i+k]))return 0;
            }
        }
    }
    return 1;
}
// The path graph has one node per original segment. A degree-two vertex
// joins two incidences; a redundant join closes a ring and costs no path.
EXPORT int tape_chains(const I* pairs,int count) noexcept {
    if(!pairs || count<1 || count>262144)return -1;
    try{
        I hi=0;
        for(int i=0;i<2*count;i++){
            if(pairs[i]<0 || pairs[i]>=1048576)return -1;
            hi=std::max(hi,pairs[i]);
        }
        struct Inc {int a=-1,b=-1;};
        std::vector<Inc> table(hi+1);
        std::vector<int> parent(count,-1);
        for(int i=0;i<2*count;i++){
            auto& t=table[pairs[i]];
            if(t.a==-1)t.a=i/2;
            else if(t.b==-1)t.b=i/2;
            else t.b=-2;
        }
        auto root=[&](int k){
            while(parent[k]>=0){
                int p=parent[k];
                if(parent[p]>=0)parent[k]=parent[p];
                k=p;
            }
            return k;
        };
        int result=count;
        for(auto t:table)if(t.b>=0){
            int a=root(t.a),b=root(t.b);
            if(a==b)continue;
            if(parent[a]>parent[b])std::swap(a,b);
            parent[a]+=parent[b];parent[b]=a;
            --result;
        }
        return result;
    }catch(...){return -1;}
}

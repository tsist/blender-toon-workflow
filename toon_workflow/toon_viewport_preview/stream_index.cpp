// SPDX-License-Identifier: GPL-3.0-or-later
// A request owns each page and its inverse mapping. No borrowed pointer escapes the call.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <vector>
#define API extern "C" __declspec(dllexport) int
using id64=int64_t;
struct Page {
    const double *xy,*maps,*weights,*phases,*scales,*specific;
    const int32_t *codes;
    const id64 *parents;
    int n, rows;
};
struct Entry {float f[16];};
static_assert(sizeof(Page)==72 && sizeof(Entry)==64);
static bool inside(int i,int n){return unsigned(i)<unsigned(n);}
API abi_index() noexcept {return 2;}

// Create descriptor values once, determine which original rows actually reach the GPU,
// and preserve first encounter order of *all* variable curves, including unused ones.
API describe_sources(const Page *pages,int count,int refs,int rows,int nc,const double *base,
                    Entry *all,int *used,int *curveOrder,int *rare,int *stat) noexcept try{
    if(count<1||count>1024||refs<1||refs>262144||rows<1||rows>1048576||nc<1||nc>8192)return -1;
    int first=0,m=0,pt=0,special=0,nknots=0,missing=0;
    std::vector<uint8_t> seen(nc);
    for(int j=0;j<count;j++){
        const Page &p=pages[j];
        if(p.n<0||p.n>refs-first||p.rows<0||p.rows>rows-m)return -2;
        for(int i=0;i<p.rows;i++){
            id64 local=p.parents[i];
            if(local==-1){++missing;continue;}
            if(local<0||local>=p.n)return -3;
            used[first+int(local)]=1;
        }
        for(int i=0;i<p.n;i++){
            int code=p.codes[i];
            if(!inside(code,nc))return -4;
            const auto a=p.maps+i*2,b=p.weights+i*2,c=p.phases+i*2;
            double scale=p.scales[i];
            double fixed=p.specific?p.specific[i]:base[code];
            double uniform=-1.;
            if(scale==0. || (a[0]==0. && a[1]==0.))uniform=0.;
            else if(a[0]==a[1] && !std::isnan(fixed))uniform=(a[0]*fixed)*scale;
            if(!std::isfinite(uniform)||uniform>1. || uniform < -1.)return -5;
            float *d=all[first+i].f;
            for(int t=0;t<4;++t)d[t]=float(p.xy[4*i+t]);
            d[4]=d[5]=0.f;
            d[6]=uniform>=0.?float(uniform):1.f;
            d[7]=float(uniform);
            d[8]=float(a[0]);d[9]=float(a[1]);d[10]=float(b[0]);d[11]=float(b[1]);
            d[12]=float(c[0]);d[13]=float(c[1]);d[14]=float(scale);d[15]=1.f;
            constexpr double tiny=std::numeric_limits<float>::min();
            bool point=std::abs(double(d[2])-d[0])<=tiny&&std::abs(double(d[3])-d[1])<=tiny;
            pt+=int(point);
            if(uniform<0.){
                if(point)rare[special++]=first+i;
                if(!seen[code]){seen[code]=1;curveOrder[nknots++]=code;}
            }
        }
        first+=p.n;
        m+=p.rows;
    }
    stat[0]=pt;stat[1]=special;stat[2]=nknots;stat[3]=missing;
    return first==refs&&m==rows?0:-6;
}catch(...){return -7;}

// Uniform descriptors sort by exact unsigned bits, retaining the first *used* record.
// Variable descriptors keep their original order. Resolve all layer-local indices once.
API resolve_sources(const Page* pages,int count,int refs,int rows,int nc,const float* table,
                    const Entry* all,int* used,Entry* compact,float* out,int* stat) noexcept try{
    if(count<1||count>1024||refs<1||refs>262144||rows<1||rows>1048576||nc<1||nc>8192)return -1;
    struct Slot {int first,index;};
    std::map<uint32_t,Slot> unique;
    auto key=[](const float& v){uint32_t b;std::memcpy(&b,&v,4);return b;};
    int included=0,packed=0;
    for(int i=0;i<refs;i++)if(used[i]){
        included++;
        if(all[i].f[7]>=0.f)unique.try_emplace(key(all[i].f[7]),Slot{i,-1});
    }
    for(auto& pair:unique){
        pair.second.index=packed;
        compact[packed++]=all[pair.second.first];
    }
    int first=0,m=0;
    for(int j=0;j<count;j++){
        const Page& page=pages[j];
        if(page.n<0||page.n>refs-first||page.rows<0||page.rows>rows-m)return -2;
        for(int i=0;i<page.n;i++){
            int src=first+i;
            if(!used[src]){used[src]=-1;continue;}
            if(all[src].f[7]>=0.f){
                auto slot=unique.find(key(all[src].f[7]));
                if(slot==unique.end())return -3;
                used[src]=slot->second.index;
            }else{
                int c=page.codes[i];
                if(!inside(c,nc)||packed>=refs)return -4;
                auto& item=compact[packed];
                item=all[src];
                item.f[4]=table[2*c];item.f[5]=table[2*c+1];
                used[src]=packed++;
            }
        }
        for(int i=0;i<page.rows;i++){
            id64 local=page.parents[i];
            if(local==-1){out[m+i]=-1.f;continue;}
            if(local<0||local>=page.n||!inside(used[first+int(local)],packed))return -5;
            out[m+i]=float(used[first+int(local)]);
        }
        first+=page.n;m+=page.rows;
    }
    stat[4]=included;stat[5]=packed;
    return first==refs&&m==rows?0:-6;
}catch(...){return -7;}

API verify_index(const id64 *idx,int n,int cap) noexcept{
    if(n<0||n>1048576||cap<0||cap>1048576)return -1;
    bool same=n==cap;
    for(int i=0;i<n;i++){
        if(idx[i]<0||idx[i]>=cap)return -1;
        same &= idx[i]==i;
    }
    return int(same);
}
struct Lane {const uint8_t *src;uint8_t *dst;int stride;};
template<int N> static void copy_lane(const Lane& x,const id64* idx,int n){
    for(int i=0;i<n;i++)std::memcpy(x.dst+i*N,x.src+idx[i]*N,N);
}
API remap_lanes(const id64 *idx,int n,int cap,const Lane *lanes,int count) noexcept{
    if(count<0||count>32||verify_index(idx,n,cap)<0)return -1;
    for(int j=0;j<count;j++){
        const auto &v=lanes[j];
        switch(v.stride){
        case 1:copy_lane<1>(v,idx,n);break;
        case 2:copy_lane<2>(v,idx,n);break;
        case 4:copy_lane<4>(v,idx,n);break;
        case 8:copy_lane<8>(v,idx,n);break;
        case 16:copy_lane<16>(v,idx,n);break;
        case 24:copy_lane<24>(v,idx,n);break;
        case 48:copy_lane<48>(v,idx,n);break;
        default:return -2;
        }
    }
    return 0;
}

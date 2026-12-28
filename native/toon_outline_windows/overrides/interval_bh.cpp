// SPDX-License-Identifier: GPL-3.0-or-later
// Private post-selection path. Inputs are ordinary contiguous arrays owned by
// one synchronous request. Output is discarded on any guard or allocation error.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
using I = std::int64_t;
extern "C" __declspec(dllexport) int toon_run_bounds_bh(
    I n, I m, const I* starts, const double* eps, const double* lo, const double* hi,
    const float* xyz, float* clips, float* bounds) noexcept {
    if (n<4096 || n>4000000 || m<1 || m>n/4 || !starts || !eps || !lo || !hi
        || !xyz || !clips || !bounds || starts[0]!=0) return 0;
    try {
        std::vector<I> order;
        for(I g=0;g<m;++g) {
            const I a=starts[g], b=g+1<m ? starts[g+1]:n;
            const double t=eps[g];
            if (a<0 || a>=b || b>n || !(t>=0 && t<0.5)) return 0;
            bool sorted=true;
            for (I k=a;k<b;++k) {
                if (!(lo[k]>=-t && lo[k]<=hi[k] && hi[k]<=1.+t)) return 0;
                if(k>a && lo[k]<lo[k-1]) sorted=false;
            }
            if(!sorted) {
                order.resize(static_cast<size_t>(b-a));
                std::iota(order.begin(),order.end(),a);
                std::stable_sort(order.begin(), order.end(),[lo](I i,I j){return lo[i]<lo[j];});
            }
            const auto ix=[&](I k){return sorted?k:order[k-a];};
            I start=a, first=ix(a), last=first;
            const auto emit=[&](I stop) {
                const float left=std::abs(lo[first])>t ? 1.f:0.f;
                const float right=std::abs(hi[last]-1.)>t ? 1.f:0.f;
                const float x0=xyz[first*6], y0=xyz[first*6+1];
                const float x1=xyz[last*6+3], y1=xyz[last*6+4];
                for(I j=start;j<stop;++j) {
                    const I i=ix(j);
                    clips[2*i]=left;clips[2*i+1]=right;
                    bounds[4*i]=x0;bounds[4*i+1]=y0;
                    bounds[4*i+2]=x1;bounds[4*i+3]=y1;
                }
            };
            for(I j=a+1;j<b;++j) {
                const I i=ix(j);
                if(lo[i]>hi[last]+t) {
                    emit(j);
                    start=j;first=last=i;
                } else if(hi[i]>hi[last]) last=i;
            }
            emit(b);
        }
        return 1;
    } catch(...) {return 0;}
}

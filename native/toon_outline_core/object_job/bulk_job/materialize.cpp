// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace {
using I=std::int64_t;

struct MeshView {
    const I* edges;
    I count;
    I original;
    I vertices;
};

struct SourceView {
    const I* pairs;
    const I* original;
    const double* windows;
    const double* weights;
    I count;
    I mesh;
};

struct Span {
    I block;
    I row;
    I category;
    double lo;
    double hi;
};

struct Output {
    I* mesh_and_edge;
    I* offsets;
    double* intervals;
    I groups;
    I written;
};

struct EdgeKey {
    I mesh;
    I edge;
    bool operator==(const EdgeKey& other) const noexcept { return mesh==other.mesh && edge==other.edge; }
};

struct Hash {
    std::size_t operator()(const EdgeKey& key) const noexcept {
        return static_cast<std::size_t>((static_cast<std::uint64_t>(key.mesh) << 32) ^ key.edge);
    }
};

using VirtualKey=std::array<I,2>;

struct Piece {
    I group;
    I category;
    double lo;
    double hi;
};

bool resolve(const MeshView& mesh,const std::vector<VirtualKey>& virtuals,const SourceView& src,I row,I& index,bool& reversed) {
    const auto a=src.pairs[row*2], b=src.pairs[row*2+1];
    if (a<0 || a>=mesh.vertices || b<0 || b>=mesh.vertices) return false;
    index=src.original[row];
    if (index<0) {
        const auto lookup=std::min(a,b)*mesh.vertices+std::max(a,b);
        const auto value=std::lower_bound(virtuals.begin(),virtuals.end(),VirtualKey{lookup,0});
        if (value==virtuals.end() || (*value)[0]!=lookup) return false;
        index=(*value)[1];
    } else if (index>=mesh.original) return false;
    const auto x=mesh.edges[index*2], y=mesh.edges[index*2+1];
    if (a==x && b==y) { reversed=false; return true; }
    if (a==y && b==x) { reversed=true; return true; }
    return false;
}

bool project(double t,const double* u,const double* w,double& value) noexcept {
    if (!(t>=0. && t<=1.)) return false;
    const auto denominator=w[0]+(1.-t)*(w[1]-w[0]);
    if (!(denominator>0. && std::isfinite(denominator))) return false;
    const auto p=t*w[0]/denominator;
    value=u[0]+p*(u[1]-u[0]);
    return std::isfinite(value);
}

bool remap(const SourceView& source,const Span& span,bool reversed,double& left,double& right) noexcept {
    const auto* u=source.windows+span.row*2;
    const auto* w=source.weights+span.row*2;
    if (!(span.lo<=span.hi && u[0]>=0. && u[0]<=u[1] && u[1]<=1.
            && w[0]>0. && w[1]>0. && std::isfinite(w[0]) && std::isfinite(w[1])
            && project(span.lo,u,w,left) && project(span.hi,u,w,right)
            && u[0]<=left && left<=right && right<=u[1])) return false;
    if (reversed) {
        const auto start=1.-right;
        right=1.-left;
        left=start;
    }
    return 0.<=left && left<=right && right<=1.;
}
}

extern "C" __declspec(dllexport) std::uint32_t toon_materialize_abi() noexcept { return 1; }

extern "C" __declspec(dllexport) int toon_materialize_object(
        const MeshView* meshes,I mesh_count,const SourceView* sources,I source_count,const Span* spans,I span_count,
        Output* output) noexcept {
    if (!meshes || !sources || !spans || !output || mesh_count<0 || source_count<0 || span_count<0
            || mesh_count>4096 || source_count>1'048'576 || span_count>1'048'576) return -1;
    try {
        std::vector<std::vector<VirtualKey>> virtuals(static_cast<std::size_t>(mesh_count));
        for (I i=0; i<mesh_count; ++i) {
            const auto& mesh=meshes[i];
            if (mesh.original<0 || mesh.original>mesh.count || mesh.vertices<0 || mesh.vertices>3'037'000'499 ||
                    (mesh.count && !mesh.edges)) return -1;
            auto& map=virtuals[i];
            map.reserve(mesh.count-mesh.original);
            for (I edge=mesh.original;edge<mesh.count;++edge) {
                const auto a=mesh.edges[edge*2],b=mesh.edges[edge*2+1];
                if (a<0 || a>=mesh.vertices || b<0 || b>=mesh.vertices) return -1;
                map.push_back({std::min(a,b)*mesh.vertices+std::max(a,b),edge});
            }
            std::sort(map.begin(),map.end());
            for (std::size_t j=1;j<map.size();++j) if (map[j-1][0]==map[j][0]) return -2;
        }
        std::unordered_map<EdgeKey,I,Hash> by_id;
        by_id.reserve(span_count);
        std::vector<Piece> pieces;
        pieces.reserve(span_count);
        I groups=0;
        for (I i=0; i<span_count; ++i) {
            const auto& span=spans[i];
            if (span.block<0 || span.block>=source_count || span.category<0 || span.category>=4) return -1;
            const auto& source=sources[span.block];
            if (source.mesh<0 || source.mesh>=mesh_count || span.row<0 || span.row>=source.count
                    || !source.pairs || !source.original || !source.windows || !source.weights) return -1;
            I edge;
            bool reversed;
            if (!resolve(meshes[source.mesh],virtuals[source.mesh],source,span.row,edge,reversed)) return -2;
            double a,b;
            // Reversed/one-ulp unstable spans go through the original exact
            // perspective remapper, with their existing error precedence.
            if (!remap(source,span,reversed,a,b)) return -3;
            if (a==b) continue;
            const auto [entry,new_edge]=by_id.try_emplace({source.mesh,edge},groups);
            if (new_edge) {
                output->mesh_and_edge[groups*2]=source.mesh;
                output->mesh_and_edge[groups*2+1]=edge;
                ++groups;
            }
            pieces.push_back({entry->second,span.category,a,b});
        }
        std::stable_sort(pieces.begin(),pieces.end(),[](const Piece& a,const Piece& b) {
            if (a.group!=b.group) return a.group<b.group;
            if (a.category!=b.category) return a.category<b.category;
            if (a.lo!=b.lo) return a.lo<b.lo;
            return a.hi<b.hi;
        });
        std::size_t cursor=0;
        I count=0;
        for (I group=0;group<groups;++group) {
            output->offsets[group*5]=count;
            for (I category=0;category<4;++category) {
                const auto first=count;
                while (cursor<pieces.size() && pieces[cursor].group==group && pieces[cursor].category==category) {
                    const auto row=pieces[cursor++];
                    if (count>first && row.lo<=output->intervals[count*2-1]) {
                        output->intervals[count*2-1]=std::max(output->intervals[count*2-1],row.hi);
                    } else {
                        output->intervals[count*2]=row.lo;
                        output->intervals[count*2+1]=row.hi;
                        ++count;
                    }
                }
                if (count-first>100'000) return -4;
                output->offsets[group*5+category+1]=count;
            }
        }
        output->groups=groups;
        output->written=count;
        return 1;
    } catch (...) { return -4; }
}

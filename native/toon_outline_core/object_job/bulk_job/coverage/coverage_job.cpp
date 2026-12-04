// SPDX-License-Identifier: GPL-3.0-or-later
// Build instead of interval_job.cpp; all older exports remain available.
#include <array>
#include "../../interval_job.cpp"
#include "../../interval_output/native_exact/pair_predicates.hpp"
#include <atomic>

namespace {
constexpr I source_capacity = 128;

struct GridSourceView {
    const double* xy;
    const I* vertices;
    I count;
    I vertex_offset;
    I remaining;
    double canvas_width;
    double canvas_height;
    double margin;
};

struct GridSourceResult {
    I* ordinals;
    double* windows;
    I* offsets;
    I* metrics;
    const I* items;
    I admitted;
    I consumed;
    I status;
};

struct CoverageInput {
    GridSourceView grid;
    const double* source_depth;
    const double* source_window;
    const double* source_w;
    const std::uint8_t* local;
    const double* projected_xy;
    const double* projected_depth;
    const I* projected_vertices;
    const std::int32_t* triangle_domain;
    const std::int32_t* triangle_object;
    const std::int32_t* triangle_source;
    const I* object_triangles;
    const std::uint8_t* object_has_polygon;
    I triangles;
    I objects;
    I source_domain;
    I limit;
    double near_plane;
    double far_plane;
};

struct CoverageOutput {
    GridSourceResult query;
    I* visible_offsets;
    I* hidden_offsets;
    double* visible_spans;
    double* hidden_spans;
    std::uint8_t* visible_categories;
    std::uint8_t* hidden_categories;
    std::uint8_t* accepted;
    I* hidden_counts;
    I* exact_zeros;
    I* single_domains;
    I capacity;
};

struct GeometryRows {
    std::array<I,source_capacity+1> starts{};
    std::array<std::int32_t,source_capacity> domains{};
    std::array<std::uint8_t,source_capacity> local{};
    std::array<double,source_capacity*4> screen{};
    std::vector<I> ids;
    std::vector<double> lo,hi,g0,g1,front_lo,front_hi;
    std::vector<std::uint8_t> front;
    std::vector<std::int32_t> projected_domains;

    void truncate(std::size_t count) {
        ids.resize(count); lo.resize(count); hi.resize(count); g0.resize(count); g1.resize(count);
        front_lo.resize(count); front_hi.resize(count); front.resize(count); projected_domains.resize(count);
    }
};

void cut_source(const CoverageInput& input, CoverageOutput& output, GeometryRows& rows, I i,
                ExactResidualStats* stats=nullptr,const std::atomic<bool>* cancel=nullptr) {
    const auto source=output.query.ordinals[i];
    const auto* window=output.query.windows+i*2;
    rows.screen[4*i]=window[0]; rows.screen[4*i+1]=window[1];
    rows.screen[4*i+2]=0.; rows.screen[4*i+3]=1.;
    rows.domains[i]=static_cast<std::int32_t>(input.source_domain);
    rows.local[i]=input.local[source];
    auto written=rows.ids.size();
    I zero_count=0;
    bool clean=rows.local[i]<=1;
    const auto start=output.query.offsets[i], stop=output.query.offsets[i+1];
    if (stop-start>max_batch_pairs) clean=false;
    for (I p=start; clean && p<stop; ++p) {
        if (cancel && !(p%64) && cancel->load(std::memory_order_relaxed)) { clean=false; break; }
        const I tri=output.query.items[p];
        if (tri<0 || tri>=input.triangles) { clean=false; break; }
        double attributes[4];
        std::uint8_t zeros=0;
        const auto state=solve_with_exact_residual(input.projected_xy+tri*6,input.projected_vertices+tri*3,
            input.projected_depth+tri*3,input.grid.xy+source*4,input.source_depth+source*2,window,input.near_plane,
            input.far_plane,attributes,zeros,stats);
        if (state==2) { clean=false; break; }
        zero_count+=zeros;
        if (!state) continue;
        auto flo=attributes[0], fhi=attributes[1];
        bool visible;
        if (!clip(-attributes[2],-attributes[3],flo,fhi,visible)) { clean=false; break; }
        rows.ids.push_back(tri);
        rows.lo.push_back(attributes[0]); rows.hi.push_back(attributes[1]);
        rows.g0.push_back(attributes[2]); rows.g1.push_back(attributes[3]);
        rows.front_lo.push_back(flo); rows.front_hi.push_back(fhi);
        rows.front.push_back(static_cast<std::uint8_t>(visible && !(attributes[2]==0. && attributes[3]==0.)));
        rows.projected_domains.push_back(input.triangle_domain[tri]);
    }
    if (!clean) { rows.truncate(written); zero_count=0; }
    rows.starts[i+1]=static_cast<I>(rows.ids.size());
    output.exact_zeros[i]=zero_count;
    output.accepted[i]=static_cast<std::uint8_t>(clean);
}

bool source_parameter(double s,const double* u,const double* w,double& p) {
    if (!(s>=0. && s<=1. && w[0]>0. && w[1]>0. && u[0]>=0. && u[0]<=u[1] && u[1]<=1.)) return false;
    const auto divisor=w[0]+(1.-s)*(w[1]-w[0]);
    if (!(divisor>0. && std::isfinite(divisor))) return false;
    const auto t=s*w[0]/divisor;
    p=u[0]+t*(u[1]-u[0]);
    return u[0]<=p && p<=u[1];
}

bool map_ranges(const double* rows,const std::uint8_t* labels,std::uint8_t constant,I first,I last,
                const double* u,const double* w,I& written,I capacity,double* output,std::uint8_t* out_labels) {
    for (I i=first;i<last;++i) {
        double a,b;
        const auto lo=rows[2*i],hi=rows[2*i+1];
        if (written==capacity || !source_parameter(lo,u,w,a) || !source_parameter(hi,u,w,b)
                || !(a<=b) || (lo<hi && a==b)) return false;
        // Preserve the empty marker for the existing hidden budget accounting.
        output[2*written]=a; output[2*written+1]=b;
        out_labels[written++]=labels ? labels[i] : constant;
    }
    return true;
}
}

extern "C" int toon_grid_source_query(void*,const GridSourceView*,GridSourceResult*) noexcept;

extern "C" __declspec(dllexport) std::uint32_t toon_object_coverage_abi() noexcept { return 1; }

extern "C" __declspec(dllexport) int toon_object_coverage_page(void* context,const CoverageInput* in,CoverageOutput* out) noexcept {
    if (!in || !out || !context || out->capacity<0 || in->grid.count<=0 || in->grid.count>source_capacity
            || in->triangles<0 || in->objects<=0 || in->source_domain<0 || in->source_domain>0x7fffffff
            || in->limit<=0 || in->limit>100'000 || !binary64_environment()) return 0;
    if (!toon_grid_source_query(context,&in->grid,&out->query)) return 0;
    out->visible_offsets[0]=out->hidden_offsets[0]=0;
    const I edges=out->query.admitted;
    if (!edges || out->query.status==2) return 1;
    try {
        GeometryRows rows;
        for (I i=0;i<edges;++i) cut_source(*in,*out,rows,i);
        const auto pair_count=static_cast<I>(rows.ids.size());
        if (pair_count>max_batch_pairs) {
            std::fill(out->accepted,out->accepted+edges,std::uint8_t{0});
            return 1;
        }
        const I capacity=std::min(in->limit,4*pair_count+edges);
        std::vector<double> blocked(pair_count*2), visible((pair_count+edges)*2), back_lo(pair_count), back_hi(pair_count);
        std::vector<double> category_spans(capacity*2), hidden_spans(capacity*2);
        std::vector<std::uint8_t> back(pair_count), category(capacity), hidden_labels(capacity);
        std::array<I,source_capacity+1> blocked_offsets, visible_offsets, category_offsets, hidden_offsets;
        std::array<I,source_capacity> single_counts;
        std::array<I,source_capacity*5> hidden_counts;
        std::array<std::uint8_t,source_capacity> failed, failed_back, certified, hidden_failed;
        std::array<double,source_capacity*2> windows;
        for (I row=0;row<edges;++row) {
            windows[row*2]=out->query.windows[row*2];
            windows[row*2+1]=out->query.windows[row*2+1];
        }
        const IntervalInput input{rows.starts.data(),rows.front_lo.data(),rows.front_hi.data(),rows.front.data(),
            windows.data(),rows.lo.data(),rows.hi.data(),rows.g0.data(),rows.g1.data(),rows.projected_domains.data(),
            rows.domains.data(),rows.local.data(),edges,pair_count,in->limit};
        IntervalOutput output{blocked_offsets.data(),visible_offsets.data(),category_offsets.data(),single_counts.data(),
            blocked.data(),visible.data(),back_lo.data(),back_hi.data(),category_spans.data(),failed.data(),back.data(),
            failed_back.data(),certified.data(),category.data(),capacity,0,0,0};
        const auto ok=toon_object_interval_job(&input,&output) && compact_hidden(edges,pair_count,in->triangles,in->objects,
            in->limit,capacity,rows.starts.data(),rows.ids.data(),rows.lo.data(),rows.hi.data(),rows.front_lo.data(),
            rows.front_hi.data(),rows.front.data(),rows.screen.data(),rows.domains.data(),rows.local.data(),
            in->triangle_domain,in->triangle_object,in->triangle_source,in->object_triangles,in->object_has_polygon,
            hidden_offsets.data(),hidden_counts.data(),hidden_failed.data(),hidden_spans.data(),hidden_labels.data());
        if (!ok) {
            std::fill(out->accepted,out->accepted+edges,std::uint8_t{0});
            return 1;
        }
        I v_used=0,h_used=0;
        for (I i=0;i<edges;++i) {
            const auto source=out->query.ordinals[i];
            I next_v=v_used,next_h=h_used;
            const auto* u=in->source_window+source*2;
            const auto* w=in->source_w+source*2;
            const auto local=rows.local[i] != 0;
            const auto empty=visible_offsets[i]==visible_offsets[i+1];
            const bool accepted=out->accepted[i] && !failed[i] && !hidden_failed[i] && (local || empty || certified[i]) &&
                (local ? map_ranges(visible.data(),nullptr,1,visible_offsets[i],visible_offsets[i+1],u,w,next_v,
                                    out->capacity,out->visible_spans,out->visible_categories)
                       : map_ranges(category_spans.data(),category.data(),0,category_offsets[i],category_offsets[i+1],u,w,
                                    next_v,out->capacity,out->visible_spans,out->visible_categories)) &&
                map_ranges(hidden_spans.data(),hidden_labels.data(),0,hidden_offsets[i],hidden_offsets[i+1],u,w,next_h,
                           out->capacity,out->hidden_spans,out->hidden_categories);
            out->accepted[i]=static_cast<std::uint8_t>(accepted);
            if (accepted) {
                v_used=next_v; h_used=next_h;
                out->single_domains[i]=single_counts[i];
                std::copy_n(hidden_counts.data()+i*5,5,out->hidden_counts+i*5);
            }
            out->visible_offsets[i+1]=v_used;
            out->hidden_offsets[i+1]=h_used;
        }
        return 1;
    } catch (...) {
        std::fill(out->accepted,out->accepted+edges,std::uint8_t{0});
        return 1;
    }
}

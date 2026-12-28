// SPDX-License-Identifier: GPL-3.0-or-later
// The emitting job owns intermediate children. Only visible, author-approved
// fragments cross the ABI, in original parent, category and interval order.
#include <atomic>
#include <cfenv>
#include <cstring>
#include <emmintrin.h>
#include <limits>
#include <memory>
#include <omp.h>


namespace {
struct SpanColumn {
    const I* edges;
    const I* starts;
    const double* spans;
    I edge_count, span_count;
};
struct LayerCut {
    const I* source_edges;
    const std::uint16_t* categories;
    SpanColumn outline, object;
};
struct LayerArrays {
    float* projected;
    double* world;
    float* widths;
    float* alphas;
    I* parents;
    std::uint16_t* categories;
    std::uint8_t* classified;
};
struct LayerStats { I selected, emitted, clipped, final_count, blocks, workers; };
struct Fragment {
    double world[6];
    float projected[6], widths[2], alphas[2];
    I parent;
    std::uint16_t category;
    bool classified;
};
using AllocateLayer = int (__cdecl*)(I, LayerArrays*);
constexpr I layer_limit = 262144;
constexpr I reservation_size = 64;

struct LayerBlock {
    std::vector<Fragment> result;
    I selected = 0, emitted = 0, clipped = 0;
    I available = 0;
    unsigned control_ak = 0;
    bool append(const Fragment& fragment, std::atomic<I>& remaining) {
        if (!available) {
            if (remaining.fetch_sub(reservation_size, std::memory_order_relaxed) < reservation_size) {
                available=reservation_size; // AK: refund and mark a blocked page
                control_ak=_mm_getcsr();
                return false;
            }
            available = reservation_size;
        }
        --available;
        result.push_back(fragment);
        return true;
    }
};

bool stopped_layer(const std::atomic<bool>* cancel) {
    return cancel && cancel->load(std::memory_order_relaxed);
}

std::pair<I,I> spans_for_edge(const SpanColumn& column, I edge) {
    if (!column.edge_count) return {0,0};
    const auto end = column.edges + column.edge_count;
    const auto found = std::lower_bound(column.edges, end, edge);
    if (found == end || *found != edge) return {0,0};
    const auto i = found - column.edges;
    return {column.starts[i], column.starts[i+1]};
}

double dot3(const double* a, const double* b) {
    // The host's 3-lane matmul rounds each product. Fusing a multiply-add
    // here can move a child across an authored one-ULP coverage interval.
    return (a[0]*b[0]+a[1]*b[1])+a[2]*b[2];
}

double conservative_clip_extent(double value) noexcept {
    // All terms are nonnegative. Three rounded products and three rounded
    // additions each have at most half an ULP error. Leave room for both this
    // order and the host's alternate reduction or FMA, also at subnormal zero.
    static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double)==sizeof(std::uint64_t));
    constexpr std::uint64_t infinity_bits=0x7ff0000000000000ull, steps=16;
    std::uint64_t bits;
    std::memcpy(&bits,&value,sizeof(bits));
    bits=std::min(bits,infinity_bits-steps)+steps;
    std::memcpy(&value,&bits,sizeof(value));
    return value;
}

bool native_extents(const StyleInput& in, I first, I count, double* edges, double* clips) noexcept {
    std::array<double,16> absolute;
    for (std::size_t i=0;i<absolute.size();++i) absolute[i]=std::abs(in.projection[i]);
    for (I i=0;i<count;++i) {
        const I parent=first+i;
        const auto* world=in.world+parent*6;
        const auto* clip=in.clip+parent*8;
        const auto* phase=in.phase+parent*2;
        const auto* width=in.width_map+parent*2;
        const auto* alpha=in.alpha_map+parent*2;
        auto* edge=edges+i*3;
        for (int axis=0;axis<3;++axis) {
            const double a=std::abs(world[axis]), b=std::abs(world[axis+3]);
            if (!(a<=1.e50 && b<=1.e50)) return false;
            edge[axis]=std::max(a,b);
        }
        for (int endpoint=0;endpoint<2;++endpoint) {
            if (!(phase[endpoint]>=0. && phase[endpoint]<=1.) ||
                !(alpha[endpoint]>=0. && alpha[endpoint]<=1.) || !(std::abs(width[endpoint])<=1.e6) ||
                !(clip[4*endpoint+3]>0.)) return false;
            for (int axis=0;axis<4;++axis) if (!std::isfinite(clip[4*endpoint+axis])) return false;
        }
        for (int axis=0;axis<4;++axis) {
            const auto* coeff=absolute.data()+axis*4;
            clips[i*4+axis]=conservative_clip_extent(dot3(edge,coeff)+coeff[3]);
        }
    }
    return true;
}

bool crop_fragment(const StyleInput& in, const Fragment& base, double lo, double hi, Fragment& row) {
    const double bounds[]{lo,hi};
    for (int endpoint=0; endpoint<2; ++endpoint) {
        const double u=bounds[endpoint];
        auto xyz=row.world+endpoint*3;
        for (int axis=0;axis<3;++axis)
            xyz[axis]=base.world[axis]+u*(base.world[axis+3]-base.world[axis]);
        double clip[4];
        for (int axis=0;axis<4;++axis) {
            const auto m=in.projection+axis*4;
            clip[axis]=dot3(xyz,m)+m[3];
            if (!std::isfinite(clip[axis])) return false;
        }
        if (clip[3]<=0.) return false;
        auto out=row.projected+endpoint*3;
        out[0]=static_cast<float>((clip[0]/clip[3]+1.)*in.canvas_width*.5);
        out[1]=static_cast<float>((clip[1]/clip[3]+1.)*in.canvas_height*.5);
        out[2]=static_cast<float>(clip[2]/clip[3]);
        row.widths[endpoint]=static_cast<float>(base.widths[0]+u*(base.widths[1]-base.widths[0]));
        row.alphas[endpoint]=static_cast<float>(base.alphas[0]+u*(base.alphas[1]-base.alphas[0]));
    }
    return true;
}

struct LastSpan {
    I edge[2]{};
    bool ready[2]{};
    std::pair<I,I> range[2]{};
    std::pair<I,I> lookup(const SpanColumn& col, I id, int slot) {
        if (!ready[slot] || edge[slot]!=id) {
            range[slot]=spans_for_edge(col,id);
            edge[slot]=id;
            ready[slot]=true;
        }
        return range[slot];
    }
};

// Lifetime ends at the layer join. Never cache the ABI inputs or any cut rows.
struct StrokeWork {
    std::vector<double> world,wide,alpha,child_clip,clipped_world;
    std::vector<I> source,kept;
    std::vector<float> projected,widths,alphas;
    void prepare(I capacity) {
        world.resize(capacity*6); wide.resize(capacity*2); alpha.resize(capacity*2);
        child_clip.resize(capacity*8); source.resize(capacity);
    }
    void clip(I emitted) {
        clipped_world.resize(emitted*6); projected.resize(emitted*6);
        widths.resize(emitted*2); alphas.resize(emitted*2);
    }
};
int append_cut(const StyleInput& in, const LayerCut* cut, Fragment& base, LayerBlock& block, LastSpan& last,
               std::atomic<I>& budget, const std::atomic<bool>* cancel) {
    if (!cut) return block.append(base,budget) ? 0 : -3;
    const auto mask=cut->categories[base.parent];
    base.category=static_cast<std::uint16_t>(mask & 0xfffc);
    if (base.category && !block.append(base,budget)) return -3;
    if (!(mask & 3)) return 0;
    const auto parent=in.world+base.parent*6;
    double delta[3];
    for (int axis=0;axis<3;++axis) delta[axis]=parent[axis+3]-parent[axis];
    const double length2=dot3(delta,delta);
    if (!std::isfinite(length2)) return -4;
    if (length2==0.) return 0;
    double u[2];
    for (int e=0;e<2;++e) {
        double relative[3];
        for (int axis=0;axis<3;++axis) relative[axis]=base.world[3*e+axis]-parent[axis];
        u[e]=dot3(relative,delta)/length2;
        if (!std::isfinite(u[e])) return -4;
    }
    const auto change=u[1]-u[0];
    if (change<=0.) return 0;
    const I edge=cut->source_edges[base.parent];
    for (int bit=1;bit<=2;++bit) {
        if (!(mask & bit)) continue;
        const auto& column=bit==1 ? cut->outline : cut->object;
        const auto range=last.lookup(column,edge,bit-1);
        if (range.first<0 || range.second<range.first || range.second>column.span_count) return -1;
        for (I i=range.first;i<range.second;++i) {
            if (!(i%64) && stopped_layer(cancel)) return -7;
            const double lo=std::max(u[0],column.spans[2*i]);
            const double hi=std::min(u[1],column.spans[2*i+1]);
            if (hi<=lo) continue;
            Fragment out=base;
            out.classified=true;
            out.category=static_cast<std::uint16_t>(bit);
            if (!crop_fragment(in,base,(lo-u[0])/change,(hi-u[0])/change,out)) return -4;
            if (!block.append(out,budget)) return -3;
        }
    }
    return 0;
}

bool project_joints(const I* parents, const double* world, const double* projection, I rows, double width, double height,
                      double padding, double* output) noexcept {
    const double extents[3]{1. + 2.*padding/width, 1. + 2.*padding/height, 1.};
    constexpr double guard = 128. * 2.220446049250313080847263336181640625e-16;
    for (I endpoint = 0; endpoint < rows*2; ++endpoint) {
        const auto* xyz = world + endpoint*3;
        auto* xyzw = output + endpoint*4;
        // Only a previously checked tail in this very same parent,
        // thread, scratch block and projection. Distinguish signed zeros.
        if (endpoint != 0 && !(endpoint & 1) &&
            parents[endpoint/2] == parents[endpoint/2-1] &&
            std::memcmp(xyz,xyz-3,3*sizeof(double)) == 0) {
            std::memcpy(xyzw,xyzw-4,4*sizeof(double));
            continue;
        }
        double error[4];
        for (int axis = 0; axis < 4; ++axis) {
            const auto* m = projection + axis*4;
            const double x = xyz[0]*m[0];
            const double y = xyz[1]*m[1];
            const double z = xyz[2]*m[2];
            const auto value = ((x+y)+z)+m[3];
            if (!std::isfinite(value) || std::abs(value) > 1.e50 || (value != 0. && std::abs(value) < 1.e-100)) {
                return false;
            }
            xyzw[axis] = value;
            error[axis] = guard * ((std::abs(x)+std::abs(y))+(std::abs(z)+std::abs(m[3])));
        }
        if (xyzw[3] <= error[3]) return false;
        for (int axis = 0; axis < 3; ++axis) {
            const double limit = xyzw[3]*extents[axis];
            const double uncertainty = error[3]*extents[axis]+error[axis];
            if (std::abs(limit-std::abs(xyzw[axis])) <= uncertainty) return false;
        }
    }
    return true;
}


struct WindowAH { I begin,end; };

inline bool sorted_ah(const double* x,I n) noexcept {
    if (!n) return true;
    if (n<0 || !x) return false;
    for (I i=0;i<n;++i) {
        std::uint64_t word;
        std::memcpy(&word,x+i,sizeof(word));
        const auto expo=word&0x7ff0000000000000ull;
        // Do not certify order across workers for non-finite values or
        // subnormal locations. Test bits, even when the owner flushes them.
        if (expo==0x7ff0000000000000ull || (!expo && (word&0x000fffffffffffffull))) return false;
        if (i && x[i]<x[i-1]) return false;
    }
    return true;
}
// Search in the same rounded phase coordinates as W, never round a
// knot index to estimate the number of cuts. No reordering of ties.
inline WindowAH window_ah(const double* k,I count,const double* p) noexcept {
    const double delta=p[1]-p[0];
    if (delta==0.) return {0,0};
    if (!std::isfinite(delta)) return {0,count};
    const double lo=std::min(p[0],p[1]),hi=std::max(p[0],p[1]);
    // At either endpoint W necessarily gets 0 or 1. Beyond the
    // endpoint, monotonic subtraction and division cannot enter (0,1).
    auto a=std::upper_bound(k,k+count,lo);
    auto b=std::lower_bound(a,k+count,hi);
    return {a-k,b-k};
}

inline double sample_ah(const double* pos,const double* values,I count,double x) noexcept {
    if (count>=16 && x>=0. && x<1.) {
        const I i=static_cast<I>(x*double(count-1));
        if (i+1<count && pos[i]<=x && x<pos[i+1] && x>pos[0]) {
            if (x==pos[i]) return values[i];
            const double slope=(values[i+1]-values[i])/(pos[i+1]-pos[i]);
            return slope*(x-pos[i])+values[i];
        }
    }
    return interpolate(pos,values,count,x);
}
static I emit_window_ah(const WindowAH* ranges_ah,
    I count, const I* sources, const double* edges, const double* clip, const double* phase,
    const double* width_map, const double* alpha_map, const double* positions, I knots,
    const double* width_positions, const double* widths, I nw,
    const double* alpha_positions, const double* alphas, I na,
    double width_scale, double alpha_scale, bool midpoint, I capacity, Emit output) noexcept {
    if (knots > 2048) return -1;
    I written = 0;
    for (I local = 0; local < count; ++local) {
        const I source = sources[local];
        const auto p = phase + 2 * source;
        const auto m = width_map + 2 * source;
        const auto a = alpha_map + 2 * source;
        const auto world = edges + 6 * source;
        const auto f = clip + 8 * source;
        const double w0 = f[3], w1 = f[7];
        const double delta_p = p[1] - p[0];
        std::array<double, 2050> cuts;
        I active = 1;
        cuts[0] = 0.;
        if (delta_p != 0.) {
            for (I knot=ranges_ah[local].begin; knot<ranges_ah[local].end; ++knot) {
                const double q = (positions[knot] - p[0]) / delta_p;
                if (q > 0. && q < 1.) cuts[active++] = q;
            }
        }
        cuts[active++] = 1.;
        if (delta_p < 0. && active > 2) std::reverse(cuts.begin() + 1, cuts.begin() + active - 1);
        double previous=-1.;
        const I begin=written;
        auto emit = [&](double low, double high) {
            if (!(high > low)) return true;
            if (written == capacity) return false;
            output.source[written] = source;
            for (int endpoint = 0; endpoint < 2; ++endpoint) {
                // Only an identical end and start on this same parent.
                const double q = endpoint ? high : low;
                if (!endpoint && written>begin && low==previous && low>0.) {
                    output.width[2*written]=output.width[2*written-1];
                    output.alpha[2*written]=output.alpha[2*written-1];
                    std::copy_n(output.world+6*written-3,3,output.world+6*written);
                    continue;
                }
                const double u = w0 > 0. && w1 > 0. ? (q / w1) / ((1. - q) / w0 + q / w1) : q;
                const double curve_phase = p[0] + q * delta_p;
                output.width[2 * written + endpoint] = (m[0] + u * (m[1] - m[0])) *
                    sample_ah(width_positions, widths, nw, curve_phase) * width_scale;
                output.alpha[2 * written + endpoint] = (a[0] + u * (a[1] - a[0])) *
                    sample_ah(alpha_positions, alphas, na, curve_phase) * alpha_scale;
                for (int axis = 0; axis < 3; ++axis) {
                    output.world[6 * written + 3 * endpoint + axis] = world[axis] + u * (world[3 + axis] - world[axis]);
                }
            }
            previous=high;
            ++written;
            return true;
        };
        for (I cut = 1; cut < active; ++cut) {
            const double low = cuts[cut - 1], high = cuts[cut];
            if (midpoint) {
                const double middle = (low + high) * .5;
                if (!emit(low, middle) || !emit(middle, high)) return -2;
            } else if (!emit(low, high)) {
                return -2;
            }
        }
    }
    return written;
}

static int clip_append_aj(const StyleInput& in,const LayerCut* cut,
    LayerBlock& block, std::atomic<I>& budget,const std::atomic<bool>* cancel,I first,const I* source,
    I count, const double* world, const double* width, const double* alpha,
    const double* clip, double canvas_w, double canvas_h, double padding) {
    const double extents[3] = {1. + 2. * padding / canvas_w, 1. + 2. * padding / canvas_h, 1.};
    LastSpan last;
    int status=0;
    I kept=0;
    for (I i = 0; i < count; ++i) {
        const auto f = clip + 8 * i;
        const auto xyz = world + 6 * i;
        double delta[4];
        for (int j = 0; j < 4; ++j) delta[j] = f[4 + j] - f[j];
        double lower = 0., upper = 1.;
        bool alive = true;
        for (int axis = 0; axis < 3; ++axis) {
            for (int sign = -1; sign < 2; sign += 2) {
                const double a = f[3] * extents[axis] + sign * f[axis];
                const double d = delta[3] * extents[axis] + sign * delta[axis];
                if (d == 0.) {
                    alive = alive && a >= 0.;
                    continue;
                }
                const double bound = -a / d;
                if (!std::isfinite(bound)) return -5;
                if (d > 0.) lower = lower > bound ? lower : bound;
                if (d < 0.) upper = upper < bound ? upper : bound;
            }
        }
        if (!alive || upper < lower) continue;
        const double bounds[2] = {lower, upper};
        const double w[2] = {f[3] + delta[3] * lower, f[3] + delta[3] * upper};
        if (w[0] <= 0. || w[1] <= 0.) continue;
        if (status) continue;
        if (!(kept%64) && stopped_layer(cancel)) {
            status=-7;
            continue;
        }
        Fragment base{};
        base.parent=first+source[i];
        for (int endpoint = 0; endpoint < 2; ++endpoint) {
            const double u = bounds[endpoint];
            const double denom = (1. - u) * f[3] + u * f[7];
            const double screen = denom != 0. ? u * f[7] / denom : u;
            for (int axis = 0; axis < 3; ++axis) {
                const double value = (f[axis] + delta[axis] * u) / w[endpoint];
                const double pixel = axis >= 2 ? value : (value + 1.) * (axis == 0 ? canvas_w : canvas_h) * .5;
                base.projected[3 * endpoint + axis] = static_cast<float>(pixel);
                base.world[3 * endpoint + axis] = xyz[axis] + u * (xyz[3 + axis] - xyz[axis]);
            }
            base.widths[endpoint] = static_cast<float>(width[2 * i] + screen * (width[2 * i + 1] - width[2 * i]));
            base.alphas[endpoint] = static_cast<float>(alpha[2 * i] + screen * (alpha[2 * i + 1] - alpha[2 * i]));
        }
        status=append_cut(in,cut,base,block,last,budget,cancel);
        ++kept;
    }
    block.clipped=kept;
    return status;
}

int compute_block(bool ordered_ah,const StyleInput& in, const LayerCut* cut, I first, I count,
                  double* xy, double* weights, LayerBlock& block, StrokeWork& reused, std::atomic<I>& budget,
                  const std::atomic<bool>* cancel) {
    std::array<I,parents_per_batch> selected;
    std::array<double,parents_per_batch*3> local_edges;
    std::array<double,parents_per_batch*4> local_clip_extents;
    const auto clip=in.clip+first*8;
    const auto phase=in.phase+first*2;
    const double* edge_extent;
    const double* clip_extent;
    if (in.edge_extent) {
        edge_extent=in.edge_extent+first*3;
        clip_extent=in.clip_extent+first*4;
    } else {
        constexpr unsigned rounding_mask = 0x6000;
        constexpr unsigned flush_subnormal_mask = 0x8040;
        constexpr unsigned exception_mask = 0x1f80;
        const auto original_control = _mm_getcsr();
        if (std::fegetround() != FE_TONEAREST || (original_control & rounding_mask) ||
            (original_control & exception_mask) != exception_mask) return -9;
        // Blender can flush subnormals on the render thread while other workers
        // use gradual underflow. Only the conservative bound needs gradual underflow.
        const auto gradual_control = original_control & ~flush_subnormal_mask;
        if (gradual_control != original_control) _mm_setcsr(gradual_control);
        const bool valid = native_extents(in, first, count, local_edges.data(), local_clip_extents.data());
        if (gradual_control != original_control) _mm_setcsr(original_control);
        if (!valid) return -8;
        edge_extent=local_edges.data();
        clip_extent=local_clip_extents.data();
    }
    const I chosen=prepare_solid(count,edge_extent,clip_extent,clip,phase,
        in.canvas_width,in.canvas_height,in.padding,selected.data(),xy+first*4,weights+first*2);
    if (chosen<0) return -2;
    block.selected=chosen;
    if (!chosen) return 0;
    // Count only knots inside each parent's phase window. Include collapsed
    // midpoints in the upper bound; emit_solid makes the final decision.
    I capacity=0;
    WindowAH ranges_ah[parents_per_batch];
    for (I i=0;i<chosen;++i) {
        const auto* p=phase+selected[i]*2;
        const double delta=p[1]-p[0];
        I spans=1;
        const auto bounds=ordered_ah?window_ah(in.knots,in.knot_count,p):WindowAH{0,in.knot_count};
        ranges_ah[i]=bounds;
        if (delta!=0.) {
            for (I k=bounds.begin;k<bounds.end;++k) {
                const double q=(in.knots[k]-p[0])/delta;
                spans += q>0. && q<1.;
            }
        }
        capacity+=spans*(1+in.midpoint);
    }
    if (capacity>rows_per_batch) return -3;
    StrokeWork ephemeral;
    auto& scratch=capacity<=1024 ? reused : ephemeral;
    scratch.prepare(capacity);
    auto& world=scratch.world; auto& wide=scratch.wide; auto& alpha=scratch.alpha;
    auto& child_clip=scratch.child_clip; auto& source=scratch.source;
    const I emitted=ordered_ah?emit_window_ah(ranges_ah,chosen,selected.data(),in.world+first*6,clip,phase,
        in.width_map+first*2,in.alpha_map+first*2,in.knots,in.knot_count,
        in.width_positions,in.widths,in.width_count,in.alpha_positions,in.alphas,in.alpha_count,
        in.width_scale,in.alpha_scale,in.midpoint!=0,capacity,
        {world.data(),wide.data(),alpha.data(),source.data()}):emit_solid(chosen,selected.data(),in.world+first*6,clip,phase,
        in.width_map+first*2,in.alpha_map+first*2,in.knots,in.knot_count,
        in.width_positions,in.widths,in.width_count,in.alpha_positions,in.alphas,in.alpha_count,
        in.width_scale,in.alpha_scale,in.midpoint!=0,capacity,
        {world.data(),wide.data(),alpha.data(),source.data()});
    if (emitted<0) return -3;
    block.emitted=emitted;
    const bool valid_projection=emitted>chosen
        ? project_joints(source.data(),world.data(),in.projection,emitted,in.canvas_width,
                         in.canvas_height,in.padding,child_clip.data())
        : project_children(world.data(),in.projection,emitted,in.canvas_width,in.canvas_height,
                           in.padding,child_clip.data());
    if (!valid_projection) return -4;
    return clip_append_aj(in,cut,block,budget,cancel,first,source.data(),emitted,
                          world.data(),wide.data(),alpha.data(),child_clip.data(),
                          in.canvas_width,in.canvas_height,in.padding);
}

// Called after the OpenMP barrier, before any output allocation.
// Each completed row, including each partial page, is still charged.
// Replace only blocked or skipped pages. Their old rows cease to count
// before we grant the exact remaining capacity to one writer at a time.
constexpr int retry_budget_ak=1;
// Windows x64 computes these columns with SSE2. Replay under the blocked
// worker's own FTZ, DAZ and rounding modes, retaining the caller's status.
// Do not enable traps on another thread. No control changes on the fast path.
struct ReplayControlAK {
    const unsigned before=_mm_getcsr();
    explicit ReplayControlAK(unsigned wanted) noexcept {
        constexpr unsigned modes=0xe040u;
        _mm_setcsr((before&~modes)|(wanted&modes));
    }
    ~ReplayControlAK() { _mm_setcsr(before); }
};
static int finish_budget_ak(bool ordered_ah,const StyleInput& in,const LayerCut* cut,
        double* xy,double* weights,std::vector<LayerBlock>& pages,StrokeWork& scratch,
        I free_rows,const std::atomic<bool>* cancel) {
    // At least one real fragment already failed to obtain a grant.
    if (free_rows<=0) return -3;
    for (I b=0;b<static_cast<I>(pages.size());++b) {
        auto& page=pages[b];
        if (page.available!=reservation_size) continue;
        if (stopped_layer(cancel)) return -7;
        const I old_rows=static_cast<I>(page.result.size());
        page.result.clear();
        free_rows+=old_rows;
        page.selected=page.emitted=page.clipped=0;
        page.available=free_rows;
        // Once the exact private allowance is consumed, append must fail.
        std::atomic<I> exhausted{0};
        const I first=b*parents_per_batch;
        int code;
        try {
            if ((page.control_ak&0x1f80u)!=0x1f80u || (_mm_getcsr()&0x1f80u)!=0x1f80u) return -9;
            ReplayControlAK guard(page.control_ak);
            code=compute_block(ordered_ah,in,cut,first,std::min(parents_per_batch,in.count-first),
                               xy,weights,page,scratch,exhausted,cancel);
        } catch (...) { code=-6; }
        if (stopped_layer(cancel)) return -7;
        if (code) return code;
        free_rows-=static_cast<I>(page.result.size());
    }
    return 0;
}

int validate_layer_input(const StyleInput& in, const std::atomic<bool>* cancel, bool allow_empty) noexcept {
    if (in.count<(allow_empty ? 0 : 1) || in.count>131072 ||
        in.knot_count<0 || in.knot_count>2048 || in.width_count<0 || in.width_count>1024 ||
        in.alpha_count<0 || in.alpha_count>1024 || (in.midpoint!=0 && in.midpoint!=1) ||
        ((in.edge_extent==nullptr) != (in.clip_extent==nullptr))) return -1;
    if (stopped_layer(cancel)) return -7;
    if (!in.count) return 0;
    if (!in.world || !in.clip || !in.phase || !in.width_map || !in.alpha_map || !in.projection ||
        (in.knot_count && !in.knots) || (in.width_count && (!in.width_positions || !in.widths)) ||
        (in.alpha_count && (!in.alpha_positions || !in.alphas))) return in.edge_extent ? -1 : -8;
    if (!in.edge_extent &&
        (!(std::abs(in.width_scale)<=1.e9 && in.alpha_scale>=0. && in.alpha_scale<=1. &&
           in.canvas_width>0. && in.canvas_width<1.e9 && in.canvas_height>0. && in.canvas_height<1.e9 &&
           in.padding>=0. && in.padding<=65536.) ||
         !std::all_of(in.projection,in.projection+16,[](double x) { return std::isfinite(x); }))) return -8;
    return 0;
}

template<class Allocate>
int emit_layer(const StyleInput& in, const LayerCut* cut, double* xy, double* weights,
               Allocate allocate, const std::atomic<bool>* cancel, LayerStats& stats) noexcept {
    const I blocks=(in.count+parents_per_batch-1)/parents_per_batch;
    const bool ordered_ah=in.knot_count>=16 && sorted_ah(in.knots,in.knot_count)
        && sorted_ah(in.width_positions,in.width_count) && sorted_ah(in.alpha_positions,in.alpha_count);
    const int workers=static_cast<int>(std::min<I>({8,blocks,omp_get_max_threads()}));
    try {
        std::vector<LayerBlock> pages(blocks);
        std::vector<StrokeWork> cache(workers);
        std::atomic<I> budget(layer_limit);
        std::atomic<int> failure(0);
        #pragma omp parallel for num_threads(workers) schedule(dynamic, 1) if(blocks>=4)
        for (I b=0;b<blocks;++b) {
            if (failure.load(std::memory_order_relaxed)) {
                pages[b].available=reservation_size; // skipped, no debit
                pages[b].control_ak=_mm_getcsr();
                continue;
            }
            int code=-7;
            if (!stopped_layer(cancel)) {
                try {
                    const I first=b*parents_per_batch;
                    code=compute_block(ordered_ah,in,cut,first,std::min(parents_per_batch,in.count-first),
                                       xy,weights,pages[b],cache[omp_get_thread_num()],budget,cancel);
                    budget.fetch_add(pages[b].available,std::memory_order_relaxed);
                } catch (...) { code=-6; }
            }
            if (code) {
                if (code==-3 && pages[b].available==reservation_size) {
                    // Never hide a real capacity, projection or allocation error.
                    int clear=0;
                    failure.compare_exchange_strong(clear,retry_budget_ak,std::memory_order_relaxed);
                } else failure.store(code,std::memory_order_relaxed);
            }
        }
        if (stopped_layer(cancel)) return -7;
        if (const int code=failure.load()) {
            if (code!=retry_budget_ak) return code;
            const int result=finish_budget_ak(ordered_ah,in,cut,xy,weights,pages,cache[0],
                                               budget.load(std::memory_order_relaxed),cancel);
            if (stopped_layer(cancel)) return -7;
            if (result) return result;
        }
        LayerStats measured{};
        measured.blocks=blocks;
        measured.workers=blocks>=4 ? workers : 1;
        for (const auto& page: pages) {
            measured.selected+=page.selected; measured.emitted+=page.emitted;
            measured.clipped+=page.clipped; measured.final_count+=static_cast<I>(page.result.size());
        }
        LayerArrays out{};
        if (const int status=allocate(measured.final_count,out)) return status;
        if (measured.final_count && (!out.projected || !out.world || !out.widths || !out.alphas || !out.parents ||
                                    (cut && (!out.categories || !out.classified)))) return -6;
        I i=0;
        for (const auto& page: pages) {
            if (stopped_layer(cancel)) return -7;
            for (const auto& row: page.result) {
                std::copy_n(row.projected,6,out.projected+i*6);
                std::copy_n(row.world,6,out.world+i*6);
                std::copy_n(row.widths,2,out.widths+i*2);
                std::copy_n(row.alphas,2,out.alphas+i*2);
                out.parents[i]=row.parent;
                if (cut) { out.categories[i]=row.category; out.classified[i]=row.classified; }
                ++i;
            }
        }
        if (stopped_layer(cancel)) return -7;
        stats=measured;
        return 0;
    } catch (...) { return -6; }
}

struct LayerGroupInput {
    const StyleInput* style;
    const LayerCut* cut;
};

struct LayerGroupRow {
    LayerStats stats;
    const float* projected;
    const double* world;
    const float* widths;
    const float* alphas;
    const I* parents;
    const std::uint16_t* categories;
    const std::uint8_t* classified;
    const double* source_xy;
    const double* source_weights;
    I source_count;
};

struct LayerGroupView {
    const LayerGroupRow* layers;
    I layer_count;
    I retained_bytes;
};

constexpr I group_layer_limit = 4096;
constexpr I group_byte_limit = 256 * 1024 * 1024;
constexpr I source_row_bytes = 6 * sizeof(double);
constexpr I fragment_row_bytes = 10 * sizeof(float) + 6 * sizeof(double) + sizeof(I);
constexpr I cut_row_bytes = sizeof(std::uint16_t) + sizeof(std::uint8_t);

template<class T>
std::unique_ptr<T[]> allocate_column(I count) {
    return count ? std::unique_ptr<T[]>(new T[count]) : nullptr;
}

bool valid_span_column(const SpanColumn& column) noexcept {
    if (!column.edge_count) return column.span_count==0;
    return column.edge_count>0 && column.span_count>=0 && column.edges && column.starts &&
           (!column.span_count || column.spans) && column.starts[0]==0 &&
           column.starts[column.edge_count]==column.span_count;
}

struct OwnedLayer {
    std::unique_ptr<float[]> projected, widths, alphas;
    std::unique_ptr<double[]> world, xy, weights;
    std::unique_ptr<I[]> parents;
    std::unique_ptr<std::uint16_t[]> categories;
    std::unique_ptr<std::uint8_t[]> classified;

    LayerArrays allocate_fragments(I count, bool cut) {
        projected=allocate_column<float>(count*6);
        world=allocate_column<double>(count*6);
        widths=allocate_column<float>(count*2);
        alphas=allocate_column<float>(count*2);
        parents=allocate_column<I>(count);
        if (cut) {
            categories=allocate_column<std::uint16_t>(count);
            classified=allocate_column<std::uint8_t>(count);
        }
        return {projected.get(),world.get(),widths.get(),alphas.get(),parents.get(),categories.get(),classified.get()};
    }

    LayerGroupRow view(LayerStats stats, I count) const noexcept {
        return {stats,projected.get(),world.get(),widths.get(),alphas.get(),parents.get(),categories.get(),
                classified.get(),xy.get(),weights.get(),count};
    }
};

struct LayerGroup {
    std::unique_ptr<OwnedLayer[]> owners;
    std::unique_ptr<LayerGroupRow[]> rows;
    I layer_count;
    I retained_bytes;

    explicit LayerGroup(I count)
        : owners(allocate_column<OwnedLayer>(count)), rows(allocate_column<LayerGroupRow>(count)),
          layer_count(count), retained_bytes(sizeof(LayerGroup)+count*(sizeof(OwnedLayer)+sizeof(LayerGroupRow))) {}

    bool reserve(I bytes) noexcept {
        if (bytes>group_byte_limit-retained_bytes) return false;
        retained_bytes+=bytes;
        return true;
    }

    int append(I index, const LayerGroupInput& input, const std::atomic<bool>* cancel) {
        if (!input.style) return -1;
        const StyleInput& style=*input.style;
        if (const int status=validate_layer_input(style,cancel,true)) return status;
        if (!style.count) {
            rows[index]={};
            return 0;
        }
        const LayerCut* cut=input.cut;
        if (cut && (!cut->source_edges || !cut->categories ||
                    !valid_span_column(cut->outline) || !valid_span_column(cut->object))) return -1;
        if (!reserve(style.count*source_row_bytes)) return -3;
        auto& owner=owners[index];
        owner.xy=allocate_column<double>(style.count*4);
        owner.weights=allocate_column<double>(style.count*2);
        auto allocate=[&](I count, LayerArrays& result) {
            if (!reserve(count*(fragment_row_bytes+(cut ? cut_row_bytes : 0)))) return -3;
            result=owner.allocate_fragments(count,cut!=nullptr);
            return 0;
        };
        LayerStats stats{};
        const int status=emit_layer(style,cut,owner.xy.get(),owner.weights.get(),allocate,cancel,stats);
        if (status) return status;
        rows[index]=owner.view(stats,style.count);
        return 0;
    }
};
}

extern "C" __declspec(dllexport) std::uint32_t toon_layer_stream_parent_inputs_abi() noexcept { return 1; }

extern "C" __declspec(dllexport) int toon_layer_stream(
    const StyleInput* in, const LayerCut* cut, double* xy, double* weights,
    AllocateLayer allocate, const std::atomic<bool>* cancel, LayerStats* stats) noexcept {
    if (!in || !xy || !weights || !allocate || !stats) return -1;
    if (const int status=validate_layer_input(*in,cancel,false)) return status;
    return emit_layer(*in,cut,xy,weights,[allocate](I count, LayerArrays& out) {
        return allocate(count,&out) ? 0 : -6;
    },cancel,*stats);
}

extern "C" __declspec(dllexport) std::uint32_t toon_layer_group_abi() noexcept { return 1; }

// Inputs are borrowed only during submit. A successful handle owns immutable
// columns for the complete group. Neither query nor release touches the inputs.
extern "C" __declspec(dllexport) void* toon_layer_group_submit(
    const LayerGroupInput* inputs, I count, const std::atomic<bool>* cancel, int* status, I* failed_layer) noexcept {
    if (status) *status=-1;
    if (failed_layer) *failed_layer=-1;
    if (!status || !failed_layer || count<0 || count>group_layer_limit || (count && !inputs)) return nullptr;
    if (stopped_layer(cancel)) {
        *status=-7;
        return nullptr;
    }
    try {
        auto group=std::make_unique<LayerGroup>(count);
        for (I i=0;i<count;++i) {
            *failed_layer=i;
            *status=group->append(i,inputs[i],cancel);
            if (*status) return nullptr;
        }
        *failed_layer=-1;
        if (stopped_layer(cancel)) {
            *status=-7;
            return nullptr;
        }
        *status=0;
        return group.release();
    } catch (...) {
        *status=-6;
        return nullptr;
    }
}

extern "C" __declspec(dllexport) int toon_layer_group_query(const void* handle, LayerGroupView* out) noexcept {
    if (!out) return -1;
    *out={};
    if (!handle) return -1;
    const auto& group=*static_cast<const LayerGroup*>(handle);
    *out={group.rows.get(),group.layer_count,group.retained_bytes};
    return 0;
}

extern "C" __declspec(dllexport) void toon_layer_group_release(void* handle) noexcept {
    delete static_cast<LayerGroup*>(handle);
}

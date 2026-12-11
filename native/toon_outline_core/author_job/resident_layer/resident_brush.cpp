// SPDX-License-Identifier: GPL-3.0-or-later
// Whole-author emission of compact distance-reduction records.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

namespace {
using I = std::int64_t;
using Cancel = std::atomic<bool>;
constexpr I max_layers = 128;
constexpr I max_rows = 262144;

struct Reduction {
    const double* curve;
    const double* origin;
    I curve_points;
    double begin, end;
    I kind;
};

struct BrushInput {
    const float* projected;
    const void* world;
    const float *widths, *alphas, *rgb;
    const double *phases, *clip_w, *lengths;
    const I* segments;
    const Reduction* reductions;
    I sources, world_double, reduction_count;
    double size;
};

struct BrushOutput {
    float *projected, *world, *widths, *alphas, *rgb, *records;
    I* parents;
    I count;
};

bool stopped(const Cancel* cancel) noexcept {
    return cancel && cancel->load(std::memory_order_relaxed);
}

double curve_value(const Reduction& reduction, double distance) noexcept {
    const double t = std::clamp((distance-reduction.begin)/(reduction.end-reduction.begin), 0., 1.);
    const double* c = reduction.curve;
    if (t <= c[0]) return c[1];
    if (t >= c[2*(reduction.curve_points-1)]) return c[2*(reduction.curve_points-1) + 1];
    I first = 0, last = reduction.curve_points-1;
    while (last - first > 1) {
        const I mid = first + (last-first)/2;
        if (c[mid*2] <= t) first = mid;
        else last = mid;
    }
    if (t == c[first*2]) return c[first*2+1];
    const double slope = (c[last*2+1] - c[first*2+1])/(c[last*2]-c[first*2]);
    return slope*(t-c[first*2]) + c[first*2+1];
}

bool valid(const BrushInput& in, const BrushOutput& out) noexcept {
    if (in.sources <= 0 || in.sources > max_rows || out.count < in.sources || out.count > max_rows
            || (in.world_double != 0 && in.world_double != 1) || in.reduction_count < 0 || in.reduction_count > 2
            || !in.projected || !in.world || !in.widths || !in.alphas || !in.phases || !in.lengths || !in.segments
            || !out.projected || !out.world || !out.widths || !out.alphas || !out.parents || !out.records
            || (in.rgb != nullptr) != (out.rgb != nullptr) || (in.reduction_count && !in.reductions)
            || !std::isfinite(in.size)) return false;
    I count = 0;
    for (I row = 0; row < in.sources; ++row) {
        const I span = in.segments[row];
        if (span < 1 || span > out.count-count || !std::isfinite(in.lengths[row])) return false;
        count += span;
    }
    if (count != out.count) return false;
    for (I i = 0; i < in.reduction_count; ++i) {
        const auto& r = in.reductions[i];
        if (!r.curve || !r.origin || r.curve_points < 2 || r.curve_points > 1024 || r.kind < 0 || r.kind > 1
                || !std::isfinite(r.begin) || !std::isfinite(r.end) || !(r.end > r.begin)) return false;
        for (int k = 0; k < 3; ++k) if (!std::isfinite(r.origin[k])) return false;
        for (I k = 0; k < r.curve_points; ++k) {
            if (!std::isfinite(r.curve[2*k]) || !std::isfinite(r.curve[2*k+1])
                    || (k && !(r.curve[2*(k-1)] < r.curve[2*k]))) return false;
        }
    }
    return true;
}

template<typename World>
int paint(const BrushInput& in, const BrushOutput& out, const Cancel* cancel) noexcept {
    I dest = 0;
    const auto* world = static_cast<const World*>(in.world);
    for (I source = 0; source < in.sources; ++source) {
        if ((source & 255) == 0 && stopped(cancel)) return 1;
        const I divisions = in.segments[source];
        const I pair = source*2, xyz = source*6;
        const double step = 1./static_cast<double>(divisions);
        const double clip0 = in.clip_w ? in.clip_w[pair] : 0.;
        const double clip1 = in.clip_w ? in.clip_w[pair+1] : 0.;
        const bool perspective = clip0 > 0. && clip1 > 0.;
        const double phase0 = in.phases[pair], phase_delta = in.phases[pair+1]-phase0;
        const double width = in.widths[pair], width_delta = in.widths[pair+1]-in.widths[pair];
        const double alpha = in.alphas[pair], alpha_delta = in.alphas[pair+1]-in.alphas[pair];
        double delta_world[3], delta_projected[3], delta_rgb[3]{};
        for (int component = 0; component < 3; ++component) {
            const I at = xyz+component;
            delta_world[component] = static_cast<double>(world[at+3]-world[at]);
            delta_projected[component] = static_cast<double>(in.projected[at+3])-in.projected[at];
            if (in.rgb) delta_rgb[component] = in.rgb[at+3]-in.rgb[at];
        }
        for (I segment = 0; segment < divisions; ++segment, ++dest) {
            if ((dest & 4095) == 0 && stopped(cancel)) return 1;
            out.parents[dest] = source;
            float* record = out.records+dest*12;
            record[2] = record[6] = record[7] = 0.f;
            record[3] = static_cast<float>(in.lengths[source]);
            for (I endpoint = 0; endpoint < 2; ++endpoint) {
                const I position = segment+endpoint;
                const double q = position == divisions ? 1. : static_cast<double>(position)*step;
                double u = q;
                if (perspective) {
                    const double part = q/clip1;
                    u = part/((1.-q)/clip0+part);
                }
                if (!std::isfinite(u)) return -3;
                double point[3];
                for (I k = 0; k < 3; ++k) {
                    const I write = dest*6+endpoint*3+k;
                    point[k] = world[xyz+k]+u*delta_world[k];
                    out.world[write] = static_cast<float>(point[k]);
                    const double projected = in.projected[xyz+k]+q*delta_projected[k];
                    // The existing compact brush's final xy adds +0.0.
                    out.projected[write] = static_cast<float>(k < 2 ? projected + 0.0 : projected);
                    if (k < 2) record[8+endpoint*2+k] = static_cast<float>(projected);
                    if (in.rgb) out.rgb[write] = static_cast<float>(in.rgb[xyz+k]+u*delta_rgb[k]);
                }
                double size = in.size, reduction_alpha = 1.;
                for (I r = 0; r < in.reduction_count; ++r) {
                    const auto& reduction = in.reductions[r];
                    const double dx = point[0]-reduction.origin[0];
                    const double dy = point[1]-reduction.origin[1];
                    const double dz = point[2]-reduction.origin[2];
                    const double d = std::sqrt((dx*dx+dy*dy)+dz*dz);
                    if (!std::isfinite(d)) return -3;
                    const double factor = curve_value(reduction, d);
                    if (reduction.kind == 0) size *= factor;
                    else reduction_alpha *= factor;
                }
                out.widths[dest*2+endpoint] = static_cast<float>((width+q*width_delta)*size);
                out.alphas[dest*2+endpoint] = static_cast<float>(alpha+q*alpha_delta);
                record[endpoint] = static_cast<float>(phase0+q*phase_delta);
                record[4+endpoint] = static_cast<float>(reduction_alpha);
            }
        }
    }
    return 0;
}
}  // namespace

extern "C" __declspec(dllexport) std::uint32_t toon_resident_brush_abi() noexcept { return 1; }

// Input jobs and output columns are consecutive, with independent offsets per
// authored layer. A cancelled/rejected batch is never eligible for publication.
extern "C" __declspec(dllexport) int toon_resident_brush_batch(
    const BrushInput* input, const BrushOutput* output, I layers, const Cancel* cancel) noexcept {
    if (!input || !output || layers < 1 || layers > max_layers) return -1;
    I total = 0;
    for (I layer = 0; layer < layers; ++layer) {
        if (stopped(cancel)) return 1;
        if (!valid(input[layer], output[layer]) || output[layer].count > max_rows-total) return -1;
        total += output[layer].count;
    }
    std::atomic<int> failure(0);
    #pragma omp parallel for schedule(dynamic, 1) if(layers > 1 && total >= 8192) num_threads(6)
    for (I layer = 0; layer < layers; ++layer) {
        if (failure.load(std::memory_order_relaxed) != 0) continue;
        const int status = input[layer].world_double ? paint<double>(input[layer], output[layer], cancel)
                                                    : paint<float>(input[layer], output[layer], cancel);
        if (status) failure.store(status, std::memory_order_relaxed);
    }
    return failure.load(std::memory_order_relaxed);
}

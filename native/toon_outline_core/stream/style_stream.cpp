// SPDX-License-Identifier: GPL-3.0-or-later
// Build this translation unit in place of the standalone frozen routed.cpp.
#include "../legacy/routed.cpp"

#include <vector>

namespace {
constexpr I parents_per_batch = 128;
constexpr I rows_per_batch = 65'536;
constexpr I route_row_limit = 1'048'576;

struct StyleInput {
    const double* world;
    const double* clip;
    const double* phase;
    const double* width_map;
    const double* alpha_map;
    const double* edge_extent;
    const double* clip_extent;
    const double* projection;
    const double* knots;
    const double* width_positions;
    const double* widths;
    const double* alpha_positions;
    const double* alphas;
    I count;
    I knot_count;
    I width_count;
    I alpha_count;
    I midpoint;
    double width_scale;
    double alpha_scale;
    double canvas_width;
    double canvas_height;
    double padding;
};

struct StyleOutput {
    float* projected;
    double* world;
    float* widths;
    float* alphas;
    I* parent;
    double* source_xy;
    double* source_weights;
    I capacity;
    I selected;
    I emitted;
    I retained;
    I legacy_submissions;
};

bool project_children(const double* world, const double* projection, I rows, double width, double height,
                      double padding, double* output) noexcept {
    const double extents[3]{1. + 2.*padding/width, 1. + 2.*padding/height, 1.};
    constexpr double guard = 128. * 2.220446049250313080847263336181640625e-16;
    for (I endpoint = 0; endpoint < rows*2; ++endpoint) {
        const auto* xyz = world + endpoint*3;
        auto* xyzw = output + endpoint*4;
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
}

extern "C" __declspec(dllexport) std::uint32_t toon_style_stream_abi() noexcept { return 1; }

extern "C" __declspec(dllexport) int toon_style_stream(const StyleInput* in, StyleOutput* out) noexcept {
    if (!in || !out || in->count <= 0 || in->count > 131'072 || in->knot_count < 0 || in->knot_count > 2048
            || in->width_count < 0 || in->width_count > 1024 || in->alpha_count < 0 || in->alpha_count > 1024
            || out->capacity <= 0 || out->capacity > route_row_limit) return -1;
    try {
        const auto rows_per_source = (in->midpoint ? 2 : 1) * std::max(in->knot_count-1, I{1});
        const auto scratch = std::min({rows_per_batch, in->count*rows_per_source, parents_per_batch*rows_per_source});
        std::vector<double> world(scratch*6), wide(scratch*2), alpha(scratch*2), clip(scratch*8);
        std::vector<I> source(scratch), kept(scratch);
        std::array<I, parents_per_batch> selected;
        I source_count = 0, emitted_count = 0, output_count = 0, legacy_calls = 0;
        for (I start = 0; start < in->count; start += parents_per_batch) {
            const auto count = std::min(parents_per_batch, in->count-start);
            const auto* parent_clip = in->clip+start*8;
            const auto* phase = in->phase+start*2;
            const auto chosen = prepare_solid(count, in->edge_extent+start*3, in->clip_extent+start*4,
                parent_clip, phase, in->canvas_width, in->canvas_height, in->padding,
                selected.data(), out->source_xy+start*4, out->source_weights+start*2);
            ++legacy_calls;
            if (chosen < 0) return -2;
            if (!chosen) continue;
            source_count += chosen;
            const auto prepared = emit_solid(chosen, selected.data(), in->world+start*6, parent_clip, phase,
                in->width_map+start*2, in->alpha_map+start*2, in->knots, in->knot_count,
                in->width_positions, in->widths, in->width_count, in->alpha_positions, in->alphas,
                in->alpha_count, in->width_scale, in->alpha_scale, in->midpoint != 0,
                std::min(rows_per_batch, chosen*rows_per_source), {world.data(), wide.data(), alpha.data(), source.data()});
            if (prepared < 0 || output_count + prepared > out->capacity) return -3;
            if (!project_children(world.data(), in->projection, prepared, in->canvas_width, in->canvas_height,
                                  in->padding, clip.data())) return -4;
            const auto visible = clip_solid(prepared, world.data(), wide.data(), alpha.data(), clip.data(),
                in->canvas_width, in->canvas_height, in->padding, {out->projected+output_count*6,
                    out->world+output_count*6, out->widths+output_count*2, out->alphas+output_count*2, kept.data()});
            if (visible < 0) return -5;
            for (I i = 0; i < visible; ++i) out->parent[output_count+i] = start+source[kept[i]];
            emitted_count += prepared;
            output_count += visible;
            legacy_calls += 2;
        }
        out->selected = source_count;
        out->emitted = emitted_count;
        out->retained = output_count;
        out->legacy_submissions = legacy_calls;
        return 0;
    } catch (...) { return -6; }
}

#include "layer_stream.hpp"
#include "material_policy.hpp"

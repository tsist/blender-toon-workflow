// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

using I = std::int64_t;

extern "C" I grid_query(void*, I, const double*, const I*, I, I, I*, I*, I*, I*);
extern "C" const I* grid_results(void*, I);

namespace {
constexpr I block_limit = 128;

struct SourcePage {
    const double* xy;
    const I* vertices;
    I count;
    I vertex_offset;
    I remaining;
    double canvas_width;
    double canvas_height;
    double margin;
};

struct QueryPage {
    I* ordinals;
    double* windows;
    I* offsets;
    I* metrics;
    const I* items;
    I admitted;
    I consumed;
    I status;
};

int screen_clip(const double* xy, const double* limits, double margin, double* span, double* mapped) {
    double lo = 0., hi = 1.;
    double deltas[2];
    for (unsigned axis = 0; axis < 2; ++axis) {
        if (!std::isfinite(xy[axis]) || !std::isfinite(xy[axis+2]) ||
                std::abs(xy[axis]) > 1.e14 || std::abs(xy[axis+2]) > 1.e14) return -1;
        const auto delta = deltas[axis] = xy[axis+2]-xy[axis];
        if (delta == 0.) {
            if (!(-margin <= xy[axis] && xy[axis] <= limits[axis])) return 0;
            continue;
        }
        const auto lower = (-margin-xy[axis])/delta;
        const auto upper = (limits[axis]-xy[axis])/delta;
        if (!std::isfinite(lower) || !std::isfinite(upper)) return -1;
        lo = std::max(lo, std::min(lower, upper));
        hi = std::min(hi, std::max(lower, upper));
        if (lo > hi) return 0;
    }
    if (!(hi > lo)) return 0;
    span[0] = lo; span[1] = hi;
    for (unsigned axis = 0; axis < 2; ++axis) {
        mapped[axis] = xy[axis]+lo*deltas[axis];
        mapped[axis+2] = xy[axis]+hi*deltas[axis];
    }
    return 1;
}
}

extern "C" __declspec(dllexport) std::uint32_t toon_grid_source_abi() noexcept { return 1; }

extern "C" __declspec(dllexport) int toon_grid_source_query(void* context, const SourcePage* input, QueryPage* output) noexcept {
    if (!context || !input || !output || input->count <= 0 || input->count > block_limit || input->remaining < 0
            || input->vertex_offset < 0 || !(input->canvas_width > 0.) || !(input->canvas_height > 0.)
            || !(input->margin >= 0.) || !std::isfinite(input->margin)) return 0;
    const double limits[2]{input->canvas_width+input->margin, input->canvas_height+input->margin};
    std::array<double, block_limit*4> projected;
    std::array<I, block_limit*2> support;
    std::array<I, block_limit+1> unused;
    I count = 0;
    for (I i = 0; i < input->count; ++i) {
        const auto state = screen_clip(input->xy+i*4, limits, input->margin, output->windows+count*2,
                                       projected.data()+count*4);
        if (state < 0) return 0;
        if (!state) continue;
        for (I end = 0; end < 2; ++end) {
            const auto vertex = input->vertices[i*2+end];
            if (vertex < 0 || vertex > std::numeric_limits<I>::max()-input->vertex_offset) return 0;
            support[count*2+end] = vertex+input->vertex_offset;
        }
        output->ordinals[count++] = i;
    }
    if (count) {
        output->admitted = grid_query(context, count, projected.data(), support.data(), input->remaining, 0,
                                       output->offsets, unused.data(), output->metrics, &output->status);
        output->consumed = output->admitted == count ? input->count : output->ordinals[output->admitted];
        output->items = grid_results(context, 0);
    } else {
        output->status = 0; output->admitted = 0; output->consumed = input->count;
        output->offsets[0] = 0;
        output->items = nullptr;
    }
    return 1;
}

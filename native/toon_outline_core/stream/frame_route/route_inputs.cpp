// SPDX-License-Identifier: GPL-3.0-or-later
// Detach the source columns of a solid, autonomous outline route in one pass.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace {
using I = std::int32_t;
using Row = std::int64_t;

struct PaintMap {
    const void* rgba;
    Row samples;
    I domain;    // 0 constant, 1 point, 2 corner.
    I channel;   // 0 mean RGB, 1 alpha, 2 red, 3 max RGB.
    I precision;
    double constant;
    double amount;
};

struct Input {
    const float* vertices;
    const I* edges;
    const I* supports;
    const I* corners0;
    const I* corners1;
    const Row* ids;
    const std::uint8_t* sides;
    const std::int8_t* kinds;
    const std::uint16_t* bits;
    const Row* phase_edges;
    const double* phase;
    const bool* active;
    const double* projection;
    Row vertex_count, edge_count, source_count, phase_count, support_offset;
    PaintMap width, alpha;
};

struct Output {
    double* world;
    double* clip;
    double* phase;
    double* width;
    double* alpha;
    I* supports;
    Row* edges;
    std::int8_t* kinds;
    std::uint16_t* bits;
    Row rows, chains;
    bool cross_eye;
};

constexpr Row max_sources = 131'072;
constexpr Row max_vertices = 1'048'576;

bool cancelled(const std::atomic<bool>* request) noexcept {
    return request && request->load(std::memory_order_relaxed);
}

bool valid_map(const PaintMap& map) noexcept {
    if (!(map.amount >= 0 && map.amount <= 1)) return false;
    if (!map.domain) return map.constant >= 0 && map.constant <= 1;
    return map.rgba && map.samples > 0 && (map.domain == 1 || map.domain == 2)
        && map.channel >= 0 && map.channel <= 3 && (map.precision == 4 || map.precision == 8);
}

bool endpoint(const PaintMap& map, I vertex, I corner, double& value) noexcept {
    value = map.constant;
    if (map.domain) {
        const auto index = map.domain == 1 ? vertex : corner;
        if (index < 0 || index >= map.samples) return false;
        double sample[4];
        for (int i = 0; i < 4; ++i) {
            const auto component = Row(index) * 4 + i;
            sample[i] = map.precision == 4 ? static_cast<const float*>(map.rgba)[component]
                                           : static_cast<const double*>(map.rgba)[component];
        }
        switch (map.channel) {
        case 0: value = ((0. + sample[0] + sample[1]) + sample[2]) / 3.; break;
        case 1: value = sample[3]; break;
        case 2: value = sample[0]; break;
        default:
            value = sample[0] > sample[1] ? sample[0] : sample[1];
            value = value > sample[2] ? value : sample[2];
            break;
        }
        if (!std::isfinite(value)) return false;
        if (value < 0.) value = 0.;
        else if (value > 1.) value = 1.;
    }
    if (map.amount != 1.) value = 1. + map.amount * (value - 1.);
    return true;
}

double project(const float* point, const double* row) noexcept {
    return ((point[0]*row[0] + point[1]*row[1]) + point[2]*row[2]) + row[3];
}

struct Incidence {
    I first = -1;
    I second = -1;
    void insert(I edge) noexcept {
        if (first == -1) first = edge;
        else if (second == -1) second = edge;
        else second = -2;
    }
};

I root(std::vector<I>& sets, I index) noexcept {
    while (sets[index] != index) {
        sets[index] = sets[sets[index]];
        index = sets[index];
    }
    return index;
}

bool buffers(const Input& in, const Output& out) noexcept {
    return in.vertices && in.edges && in.supports && in.corners0 && in.corners1 && in.ids
        && in.sides && in.kinds && in.bits && in.phase_edges && in.phase && in.active && in.projection
        && out.world && out.clip && out.phase && out.width && out.alpha && out.supports
        && out.edges && out.kinds && out.bits;
}
}

extern "C" __declspec(dllexport) int toon_style_route_sources(
    const Input* in, Output* out, const std::atomic<bool>* cancel) noexcept {
    if (!in || !out || !buffers(*in, *out) || in->vertex_count <= 0 || in->vertex_count > max_vertices
        || in->source_count <= 0 || in->source_count > max_sources || in->edge_count < in->source_count
        || in->phase_count < in->source_count || in->phase_count > max_sources
        || in->support_offset < 0 || in->support_offset > std::numeric_limits<I>::max()
        || !valid_map(in->width) || !valid_map(in->alpha)) return -1;
    if (cancelled(cancel)) return -7;
    try {
        for (int axis = 0; axis < 16; ++axis) {
            if (!std::isfinite(in->projection[axis])) return -1;
        }
        std::vector<Incidence> degree(in->vertex_count);
        std::vector<I> sets(in->source_count);
        std::iota(sets.begin(), sets.end(), I{0});
        Row selected = 0;
        Row phase_row = 0;
        bool cross_eye = false;
        Row previous_edge = -1;
        for (I source = 0; source < in->source_count; ++source) {
            if ((source & 511) == 0 && cancelled(cancel)) return -7;
            const auto edge = in->ids[source];
            if (edge <= previous_edge || edge >= in->edge_count || in->sides[source] > 1) return -2;
            previous_edge = edge;
            while (phase_row < in->phase_count && in->phase_edges[phase_row] < edge) ++phase_row;
            if (phase_row == in->phase_count || in->phase_edges[phase_row] != edge) return -2;
            const bool active = in->active[phase_row];
            const auto* corners = in->sides[source] ? in->corners1 : in->corners0;
            for (int end = 0; end < 2; ++end) {
                const auto at = edge*2 + end;
                const auto vertex = in->edges[at];
                const auto phase = in->phase[phase_row*2 + end];
                if (vertex < 0 || vertex >= in->vertex_count || !(phase >= 0. && phase <= 1.)) return -2;
                degree[vertex].insert(source);
                const auto* point = in->vertices + Row(vertex)*3;
                const auto w = project(point, in->projection + 12);
                cross_eye |= !(w > 0.);
                // Legacy validates authored maps for all route sources before its phase filter.
                double width, alpha;
                if (!endpoint(in->width, vertex, corners[at], width)
                    || !endpoint(in->alpha, vertex, corners[at], alpha)) return -2;
                if (!active) continue;
                const auto selected_end = selected*2 + end;
                auto* world = out->world + selected_end*3;
                auto* clip = out->clip + selected_end*4;
                std::copy_n(point, 3, world);
                for (int axis = 0; axis < 3; ++axis) clip[axis] = project(point, in->projection+axis*4);
                clip[3] = w;
                const auto support = in->supports[at];
                const auto tag = support < 0 ? 0 : support + in->support_offset;
                if (tag > std::numeric_limits<I>::max()) return -2;
                out->supports[selected_end] = static_cast<I>(tag);
                out->phase[selected_end] = phase;
                out->width[selected_end] = width;
                out->alpha[selected_end] = alpha;
            }
            if (active) {
                out->edges[selected] = edge;
                out->kinds[selected] = in->kinds[source];
                out->bits[selected++] = in->bits[source];
            }
        }
        Row chains = in->source_count;
        for (Row vertex = 0; vertex < in->vertex_count; ++vertex) {
            if ((vertex & 511) == 0 && cancelled(cancel)) return -7;
            const auto& join = degree[vertex];
            if (join.second < 0) continue;
            const auto a = root(sets, join.first), b = root(sets, join.second);
            if (a != b) {
                sets[b] = a;
                --chains;
            }
        }
        if (cancelled(cancel)) return -7;
        out->rows = selected;
        out->chains = chains;
        out->cross_eye = cross_eye;
        return 0;
    } catch (...) {
        return -6;
    }
}

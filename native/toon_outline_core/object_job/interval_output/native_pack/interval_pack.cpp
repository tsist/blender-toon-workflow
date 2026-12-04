// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <tuple>
#include <unordered_set>
#include <vector>

namespace {
using Index = std::int64_t;

struct PackInput {
    const Index* keys;             // (mesh, edge), in legacy visible-then-hidden order
    const std::uint8_t* channels;  // visible outline, visible object, hidden outline, hidden object
    const double* ranges;          // ascending endpoints in source order
    const std::uint8_t* reverse;   // optional: convert (lo, hi) to (1-hi, 1-lo)
    Index mesh_count, row_count;
};

struct PackOutput {
    Index* ordered;        // 2 * row_count entries, one pair per first positive hit
    Index* group_edges;    // 4 * mesh_count + 1 entries, offsets in edges
    Index* group_spans;    // 4 * mesh_count + 1 entries, offsets in spans
    Index* edges;          // at most row_count entries, ascending within each group
    Index* starts;         // at most row_count + 4 * mesh_count entries, local span offsets
    double* spans;         // at most row_count pairs, ascending and disjoint within each edge
    Index ordered_count;
};

struct Key {
    Index mesh, edge;
    bool operator==(const Key& other) const noexcept {
        return mesh == other.mesh && edge == other.edge;
    }
};

struct KeyHash {
    std::size_t operator()(const Key& key) const noexcept {
        const auto edge = std::hash<Index>{}(key.edge);
        const auto mesh = std::hash<Index>{}(key.mesh);
        return edge ^ (mesh + 0x9e3779b97f4a7c15ULL + (edge << 6) + (edge >> 2));
    }
};

struct Range {
    Index group, edge;
    double lo, hi;
    Index input_order;
};

bool pack(const PackInput& in, PackOutput& out) {
    constexpr auto max_index = std::numeric_limits<Index>::max();
    if (in.mesh_count < 0 || in.mesh_count > (max_index - 1) / 4 ||
        in.row_count < 0 || in.row_count > max_index / 2 ||
        in.row_count > max_index - 4 * in.mesh_count ||
        !out.group_edges || !out.group_spans ||
        (in.mesh_count && !out.starts) ||
        (in.row_count && (!in.keys || !in.channels || !in.ranges || !out.ordered ||
                          !out.edges || !out.spans))) return false;

    std::vector<Range> rows;
    std::unordered_set<Key, KeyHash> seen;
    rows.reserve(static_cast<std::size_t>(in.row_count));
    seen.reserve(static_cast<std::size_t>(in.row_count));
    Index ordered = 0;
    for (Index i = 0; i < in.row_count; ++i) {
        const Key key{in.keys[2 * i], in.keys[2 * i + 1]};
        const auto channel = in.channels[i];
        double lo = in.ranges[2 * i], hi = in.ranges[2 * i + 1];
        if (key.mesh < 0 || key.mesh >= in.mesh_count || key.edge < 0 || channel >= 4 ||
            !std::isfinite(lo) || !std::isfinite(hi) || !(0. <= lo && lo <= hi && hi <= 1.)) return false;
        if (in.reverse && in.reverse[i]) {
            const auto flipped_lo = 1. - hi;
            hi = 1. - lo;
            lo = flipped_lo;
        }
        // Zero markers contribute neither coverage nor a first hit. Positive
        // representable spans are preserved, including one-ULP intervals.
        if (lo == hi) continue;
        if (seen.insert(key).second) {
            out.ordered[2 * ordered] = key.mesh;
            out.ordered[2 * ordered + 1] = key.edge;
            ++ordered;
        }
        rows.push_back({4 * key.mesh + channel, key.edge, lo, hi, i});
    }
    std::sort(rows.begin(), rows.end(), [](const Range& a, const Range& b) {
        return std::tie(a.group, a.edge, a.lo, a.hi, a.input_order) <
               std::tie(b.group, b.edge, b.lo, b.hi, b.input_order);
    });

    auto row = rows.cbegin();
    Index used_edges = 0, used_spans = 0;
    for (Index group = 0; group < 4 * in.mesh_count; ++group) {
        out.group_edges[group] = used_edges;
        out.group_spans[group] = used_spans;
        while (row != rows.cend() && row->group == group) {
            const auto edge = row->edge;
            const auto edge_start = used_spans;
            out.starts[group + used_edges] = used_spans - out.group_spans[group];
            out.edges[used_edges++] = edge;
            do {
                double lo = row->lo, hi = row->hi;
                ++row;
                while (row != rows.cend() && row->group == group && row->edge == edge && row->lo <= hi) {
                    hi = std::max(hi, row->hi);
                    ++row;
                }
                out.spans[2 * used_spans] = lo;
                out.spans[2 * used_spans + 1] = hi;
                ++used_spans;
                if (used_spans - edge_start > 100'000) return false;
            } while (row != rows.cend() && row->group == group && row->edge == edge);
        }
        out.starts[group + used_edges] = used_spans - out.group_spans[group];
    }
    out.group_edges[4 * in.mesh_count] = used_edges;
    out.group_spans[4 * in.mesh_count] = used_spans;
    out.ordered_count = ordered;
    return true;
}
}

extern "C" __declspec(dllexport) std::uint32_t toon_object_interval_pack_abi() noexcept { return 1; }

extern "C" __declspec(dllexport) int toon_object_interval_pack(const PackInput* in, PackOutput* out) noexcept {
    if (!in || !out) return 0;
    try {
        return pack(*in, *out) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

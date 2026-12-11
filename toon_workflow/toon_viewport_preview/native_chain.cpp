// SPDX-License-Identifier: GPL-3.0-or-later
// Stable exact-endpoint traversal for Blender boundary phases.
#include <algorithm>
#include <cstdint>
#include <vector>

namespace {
using Index = std::int32_t;
using Checkpoint = int (__cdecl*)();
constexpr Index max_sources = 100'000;
constexpr Index checkpoint_stride = 256;
static_assert(sizeof(void*) == 8 && sizeof(Index) == 4);
}

extern "C" __declspec(dllexport) std::uint32_t native_chain_abi() noexcept {
    return 1;
}

// One half-edge is 2 * source index + endpoint side. The caller supplies
// lexicographic vertex/source ranks. The walk never reads coordinates.
extern "C" __declspec(dllexport) Index walk_boundary(
    const Index* ends, const Index* source_rank, Index sources, Index vertices,
    Index* steps, Index* offsets, Index* terminals, Index* degrees,
    Checkpoint checkpoint) noexcept {
    if (sources <= 0 || sources > max_sources || vertices <= 0 || vertices > sources * 2
            || !ends || !source_rank || !steps || !offsets || !terminals || !degrees || !checkpoint) {
        return -2;
    }
    try {
        if (checkpoint()) return -1;
        auto cooperate = [&](Index work) {
            return work % checkpoint_stride == 0 && checkpoint();
        };
        const Index half_count = sources * 2;
        std::fill(degrees, degrees + vertices, 0);
        for (Index half = 0; half < half_count; ++half) {
            if (cooperate(half)) return -1;
            if (ends[half] < 0 || ends[half] >= vertices) return -2;
            ++degrees[ends[half]];
        }
        std::vector<Index> starts(static_cast<std::size_t>(vertices) + 1);
        for (Index vertex = 0; vertex < vertices; ++vertex) {
            if (cooperate(vertex)) return -1;
            starts[vertex + 1] = starts[vertex] + degrees[vertex];
        }
        std::vector<Index> adjacency(static_cast<std::size_t>(half_count));
        auto next = starts;
        for (Index half = 0; half < half_count; ++half) {
            if (cooperate(half)) return -1;
            adjacency[next[ends[half]]++] = half;
        }
        auto branch_order = [&](Index a, Index b) {
            if (ends[a ^ 1] != ends[b ^ 1]) return ends[a ^ 1] < ends[b ^ 1];
            if ((a & 1) != (b & 1)) return (a & 1) < (b & 1);
            return source_rank[a / 2] < source_rank[b / 2];
        };
        auto loop_order = [&](Index a, Index b) {
            if (ends[a ^ 1] != ends[b ^ 1]) return ends[a ^ 1] < ends[b ^ 1];
            if (source_rank[a / 2] != source_rank[b / 2]) return source_rank[a / 2] < source_rank[b / 2];
            return (a & 1) < (b & 1);
        };
        for (Index vertex = 0; vertex < vertices; ++vertex) {
            if (cooperate(vertex)) return -1;
            if (degrees[vertex] <= 2) continue;
            if (degrees[vertex] > checkpoint_stride && checkpoint()) return -1;
            std::sort(adjacency.begin() + starts[vertex], adjacency.begin() + starts[vertex + 1], branch_order);
            if (degrees[vertex] > checkpoint_stride && checkpoint()) return -1;
        }

        std::vector<std::uint8_t> seen(static_cast<std::size_t>(sources));
        Index chain_count = 0;
        Index step_count = 0;
        Index branch_work = 0;
        offsets[0] = 0;
        auto follow = [&](Index start, Index half) {
            Index terminal = start;
            while (true) {
                if (cooperate(step_count)) return false;
                seen[half / 2] = 1;
                steps[step_count++] = half;
                terminal = ends[half ^ 1];
                if (degrees[terminal] != 2) break;
                const Index first = adjacency[starts[terminal]];
                const Index second = adjacency[starts[terminal] + 1];
                const Index other = first / 2 == half / 2 ? second : first;
                if (seen[other / 2]) break;
                half = other;
            }
            terminals[2 * chain_count] = start;
            terminals[2 * chain_count + 1] = terminal;
            offsets[++chain_count] = step_count;
            return true;
        };
        for (Index vertex = 0; vertex < vertices; ++vertex) {
            if (cooperate(vertex)) return -1;
            if (degrees[vertex] == 2) continue;
            for (Index slot = starts[vertex]; slot < starts[vertex + 1]; ++slot) {
                if (cooperate(branch_work++)) return -1;
                const Index half = adjacency[slot];
                if (!seen[half / 2] && !follow(vertex, half)) return -1;
            }
        }
        for (Index vertex = 0; vertex < vertices; ++vertex) {
            if (cooperate(vertex)) return -1;
            if (degrees[vertex] != 2) continue;
            Index a = adjacency[starts[vertex]];
            Index b = adjacency[starts[vertex] + 1];
            if (loop_order(b, a)) std::swap(a, b);
            if (seen[a / 2]) a = b;
            if (!seen[a / 2] && !follow(vertex, a)) return -1;
        }
        if (checkpoint()) return -1;
        return step_count == sources ? chain_count : -2;
    } catch (...) {
        return -3;
    }
}

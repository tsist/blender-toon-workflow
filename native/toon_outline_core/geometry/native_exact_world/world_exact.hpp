// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <atomic>
#include <cstdint>

namespace toon::outline::world_exact {

enum class Kind : std::int32_t {
    invalid_input = -1,
    arithmetic_unqualified = -2,
    collapsed_binary64 = -3,
    internal_inconsistency = -4,
    none = 0,
    segment = 1,
    point = 2,
    coplanar = 3,
    shared_edge = 4,
    degenerate = 5,
};

struct Result {
    double endpoints[2][3];
    std::uint8_t masks[2][2];
    Kind kind;
};

// Direct native integration point. Values are published only for Kind::segment.
Kind solve(const double* left, const double* right, unsigned axis, Result& result) noexcept;

}

extern "C" __declspec(dllexport) int toon_world_exact_resolve(
    const double* triangles, std::uint64_t triangle_count, const std::uint32_t* pairs,
    const std::uint8_t* axes, std::uint64_t count, const std::atomic<bool>* cancel,
    toon::outline::world_exact::Result* results) noexcept;

// SPDX-License-Identifier: GPL-3.0-or-later
// Prepare Object's legacy Float32 winding and degeneracy columns in one pass.
#include <atomic>
#include <cmath>
#include <cstdint>
#include <immintrin.h>
#include <limits>

#pragma float_control(precise, on, push)
#pragma fp_contract(off)

namespace {
using Count = std::int64_t;
struct Point { float x, y, z; };

Point load(const float* in) noexcept { return {in[0], in[1], in[2]}; }
Point minus(Point a, Point b) noexcept { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
Point cross(Point a, Point b) noexcept {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}
bool finite(Point a) noexcept {
    return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z);
}

bool compatible_float_environment() noexcept {
    // No DAZ, no FTZ, and round to nearest on this worker.
    constexpr unsigned incompatible = 0xE040;
    return (_mm_getcsr() & incompatible) == 0;
}

template<class Index>
bool process(const float* vertices, Count vertices_count, const Index* indices, const float* captured,
             Count row, float* output, std::uint8_t* valid) noexcept {
    Point normal{};
    if (captured) {
        // Only the exact Float32 product of the same current detached Mesh is
        // accepted by the caller. Float64 capture crosses use other rounding.
        normal = load(captured+3*row);
    } else {
        const auto triangle = indices+3*row;
        const auto a = static_cast<Count>(triangle[0]);
        const auto b = static_cast<Count>(triangle[1]);
        const auto c = static_cast<Count>(triangle[2]);
        if (a < 0 || b < 0 || c < 0 || a >= vertices_count || b >= vertices_count || c >= vertices_count)
            return false;
        const auto first = load(vertices+3*a);
        const auto second = load(vertices+3*b);
        const auto third = load(vertices+3*c);
        if (!finite(first) || !finite(second) || !finite(third)) return false;
        normal = cross(minus(second, first), minus(third, first));
    }
    if (!finite(normal)) return false;
    const float squared = (normal.x*normal.x+normal.y*normal.y)+normal.z*normal.z;
    if (!std::isfinite(squared)) return false;
    const float norm = std::sqrt(squared);
    valid[row] = norm > 0.f;
    if (valid[row]) normal = {normal.x/norm, normal.y/norm, normal.z/norm};
    auto result = output+3*row;
    result[0] = normal.x;
    result[1] = normal.y;
    result[2] = normal.z;
    return true;
}
}

extern "C" __declspec(dllexport) int toon_object_winding_columns(
    const float* vertices, Count vertices_count, const void* triangles, int index_bytes,
    const float* captured_float32_cross, Count triangle_count, int workers,
    float* normals, std::uint8_t* valid, std::int32_t* zero_ids, Count* zero_count,
    const std::atomic<bool>* cancel) noexcept {
    if (!zero_count || vertices_count < 0 || vertices_count >= std::numeric_limits<std::int32_t>::max() ||
        triangle_count < 0 || triangle_count >= std::numeric_limits<std::int32_t>::max() ||
        workers < 1 || workers > 8 || (index_bytes != 4 && index_bytes != 8)) return 1;
    *zero_count = 0;
    if (cancel && cancel->load(std::memory_order_relaxed)) return 3;
    if (!triangle_count) return 0;
    if (!normals || !valid || !zero_ids || (!captured_float32_cross && (!vertices || !triangles))) return 1;
    std::atomic<bool> rejected{false};
    std::atomic<bool> cancelled{false};
    #pragma omp parallel if(workers > 1 && triangle_count >= 16000) num_threads(workers)
    {
        const bool compatible = compatible_float_environment();
        if (!compatible) rejected.store(true, std::memory_order_relaxed);
        #pragma omp for schedule(static)
        for (Count i=0; i<triangle_count; ++i) {
            if ((i&255) == 0 && cancel && cancel->load(std::memory_order_relaxed))
                cancelled.store(true, std::memory_order_relaxed);
            if (!compatible || (cancel && cancelled.load(std::memory_order_relaxed))) continue;
            const bool ok = index_bytes == 4
                ? process(vertices, vertices_count, static_cast<const std::int32_t*>(triangles),
                          captured_float32_cross, i, normals, valid)
                : process(vertices, vertices_count, static_cast<const std::int64_t*>(triangles),
                          captured_float32_cross, i, normals, valid);
            if (!ok) rejected.store(true, std::memory_order_relaxed);
        }
    }
    if (cancel && cancel->load(std::memory_order_relaxed)) return 3;
    if (rejected.load(std::memory_order_relaxed)) return 2;
    Count out = 0;
    for (Count i=0; i<triangle_count; ++i) {
        if (!valid[i]) zero_ids[out++] = static_cast<std::int32_t>(i);
    }
    *zero_count = out;
    return 0;
}

#pragma float_control(pop)

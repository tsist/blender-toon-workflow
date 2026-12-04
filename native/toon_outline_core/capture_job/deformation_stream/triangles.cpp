// SPDX-License-Identifier: GPL-3.0-or-later
// Derive detached Blender triangle columns from the current ordered corners.
#include <algorithm>
#include <cstdint>

namespace {
using I = std::int32_t;
using Count = std::int64_t;
constexpr Count max_count = 8'000'000;

bool in_range(Count item, Count size) noexcept {
    return item >= 0 && item < size;
}
}

extern "C" __declspec(dllexport) std::uint32_t toon_capture_triangle_columns_abi() noexcept { return 1; }

extern "C" __declspec(dllexport) int toon_capture_triangle_columns(
        const I* loop_vertex, const I* triangle_loops, const I* face_start, const I* face_total,
        Count vertices, Count loops, Count triangles, Count faces,
        I* triangle_vertices, I* triangle_polygon) noexcept {
    if (vertices < 0 || vertices > max_count || loops < 0 || loops > max_count || triangles < 0 ||
        triangles > max_count || faces < 0 || faces > max_count) return 0;
    if (!faces) return loops == 0 && triangles == 0;
    if (!loop_vertex || !triangle_loops || !face_start || !face_total || !triangle_vertices || !triangle_polygon)
        return 0;

    Count expected_loops = 0;
    Count expected_triangles = 0;
    for (Count face = 0; face < faces; ++face) {
        const Count total = face_total[face];
        if (face_start[face] != expected_loops || total < 3 || total > loops-expected_loops) return 0;
        expected_loops += total;
        expected_triangles += total-2;
    }
    if (expected_loops != loops || expected_triangles != triangles) return 0;

    // MeshLoopTriangle is normally emitted in polygon order. The binary
    // lookup handles valid reordered input while retaining the exact order.
    Count owner = 0;
    for (Count row = 0; row < triangles; ++row) {
        const I* triangle = triangle_loops+3*row;
        const Count first = triangle[0];
        if (!in_range(first, loops)) return 0;
        if (first < face_start[owner] || first >= Count(face_start[owner])+face_total[owner]) {
            if (owner+1 < faces && first >= face_start[owner+1] &&
                first < Count(face_start[owner+1])+face_total[owner+1]) ++owner;
            else owner = std::upper_bound(face_start, face_start+faces, first) - face_start - 1;
        }
        const Count low = face_start[owner];
        const Count high = low+face_total[owner];
        I* vertices_out = triangle_vertices+3*row;
        for (Count corner = 0; corner < 3; ++corner) {
            const Count loop = triangle[corner];
            if (loop < low || loop >= high || !in_range(loop_vertex[loop], vertices)) return 0;
            vertices_out[corner] = loop_vertex[loop];
        }
        triangle_polygon[row] = static_cast<I>(owner);
    }
    return 1;
}

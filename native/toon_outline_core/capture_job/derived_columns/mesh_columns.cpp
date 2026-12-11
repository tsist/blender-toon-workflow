// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>

#define TOON_EXPORT extern "C" __declspec(dllexport)
#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#endif

namespace {

using Index = std::int32_t;
using Wide = std::int64_t;

struct Input {
    const float* local_vertices;
    const float* local_normals;
    const float* local_centers;
    const double* world_matrix;
    const double* normal_matrix;
    const Index* triangles;
    const Index* edge_face0;
    const Index* edge_face1;
    const void* edge_counts;
    const Index* face_material;
    Index vertices, faces, triangle_count, real_edges, all_edges;
    Index count_bytes, threads, already_transformed;
};

struct Output {
    float* vertices;
    double* normals;
    double* centers;
    double* triangle_normals;
    double* triangle_centers;
    double* normal_dot;
    std::uint8_t* material_boundary;
};

struct Point { double x, y, z; };

template<class T>
Point load(const T* source) noexcept {
    return {source[0], source[1], source[2]};
}

template<class T>
void store(T* out, Point value) noexcept {
    out[0] = static_cast<T>(value.x);
    out[1] = static_cast<T>(value.y);
    out[2] = static_cast<T>(value.z);
}

bool finite(Point point) noexcept {
    return std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z);
}

double dot(Point a, Point b) noexcept {
    return (a.x*b.x + a.y*b.y) + a.z*b.z;
}

Point difference(Point a, Point b) noexcept {
    return {a.x-b.x, a.y-b.y, a.z-b.z};
}

Point cross(Point a, Point b) noexcept {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}

Point world_point(const double* transform, Point point) noexcept {
    return {dot(load(transform), point) + transform[3],
            dot(load(transform+4), point) + transform[7],
            dot(load(transform+8), point) + transform[11]};
}

Point normalized(const double* normal, Point direction) noexcept {
    Point result{dot(load(normal), direction), dot(load(normal+3), direction),
                 dot(load(normal+6), direction)};
    const double magnitude = std::sqrt(dot(result, result));
    if (!std::isfinite(magnitude)) return {magnitude, magnitude, magnitude};
    const double length = std::max(magnitude, std::numeric_limits<double>::min());
    return {result.x/length, result.y/length, result.z/length};
}

template<class T>
bool valid_vertices(const T* source, Index count, Index index) noexcept {
    return source && index >= 0 && index < count;
}

bool valid(const Input& in, const Output& out) noexcept {
    if (in.vertices < 0 || in.faces < 0 || in.triangle_count < 0 || in.real_edges < 0 ||
        in.all_edges < in.real_edges || (in.count_bytes != 4 && in.count_bytes != 8) ||
        in.threads < 1 || in.threads > 64 ||
        (in.already_transformed != 0 && in.already_transformed != 1)) return false;
    if ((in.vertices && !out.vertices) || (in.faces && (!out.normals || !out.centers || !in.face_material)) ||
        (in.triangle_count && (!in.triangles || !out.triangle_normals || !out.triangle_centers)) ||
        (in.real_edges && (!in.edge_face0 || !in.edge_face1 || !in.edge_counts || !out.material_boundary)) ||
        (in.all_edges && !out.normal_dot)) return false;
    return in.already_transformed || (in.world_matrix && in.normal_matrix &&
        (!in.vertices || in.local_vertices) && (!in.faces || (in.local_normals && in.local_centers)));
}

} // namespace

TOON_EXPORT int toon_outline_derived_columns(const Input* source, Output* result) noexcept {
    if (!source || !result || !valid(*source, *result)) return 1;
    const auto& in = *source;
    auto& out = *result;
    const bool transform = in.already_transformed == 0;
    if (transform) {
        for (Index j = 0; j < 16; ++j)
            if (!std::isfinite(in.world_matrix[j])) return 2;
        for (Index j = 0; j < 9; ++j)
            if (!std::isfinite(in.normal_matrix[j])) return 2;
    }
    std::atomic<bool> invalid{false};
    const auto work = Wide(in.vertices) + in.faces + in.triangle_count + in.all_edges;
    #pragma omp parallel if(work >= 48000) num_threads(in.threads)
    {
        if (transform) {
            #pragma omp for schedule(static) nowait
            for (Wide row = 0; row < in.vertices; ++row) {
                auto point = world_point(in.world_matrix, load(in.local_vertices + 3*row));
                const double largest = std::numeric_limits<float>::max();
                if (!finite(point) || std::abs(point.x) > largest || std::abs(point.y) > largest ||
                    std::abs(point.z) > largest) {
                    invalid.store(true, std::memory_order_relaxed);
                    point = {};
                }
                store(out.vertices + 3*row, point);
            }
            #pragma omp for schedule(static) nowait
            for (Wide row = 0; row < in.faces; ++row) {
                const auto normal = normalized(in.normal_matrix, load(in.local_normals + 3*row));
                const auto center = world_point(in.world_matrix, load(in.local_centers + 3*row));
                if (!finite(normal) || !finite(center)) invalid.store(true, std::memory_order_relaxed);
                store(out.normals + 3*row, normal);
                store(out.centers + 3*row, center);
            }
            #pragma omp barrier
        }
        #pragma omp for schedule(static) nowait
        for (Wide row = 0; row < in.triangle_count; ++row) {
            const auto face = in.triangles + 3*row;
            if (!valid_vertices(out.vertices, in.vertices, face[0]) ||
                !valid_vertices(out.vertices, in.vertices, face[1]) ||
                !valid_vertices(out.vertices, in.vertices, face[2])) {
                invalid.store(true, std::memory_order_relaxed);
                continue;
            }
            const auto a = load(out.vertices + 3*Wide(face[0]));
            const auto b = load(out.vertices + 3*Wide(face[1]));
            const auto c = load(out.vertices + 3*Wide(face[2]));
            if (!transform && (!finite(a) || !finite(b) || !finite(c))) {
                invalid.store(true, std::memory_order_relaxed);
                continue;
            }
            store(out.triangle_normals + 3*row, cross(difference(b, a), difference(c, a)));
            store(out.triangle_centers + 3*row,
                  Point{((a.x+b.x)+c.x)/3., ((a.y+b.y)+c.y)/3., ((a.z+b.z)+c.z)/3.});
        }
        #pragma omp for schedule(static)
        for (Wide row = 0; row < in.all_edges; ++row) {
            if (row >= in.real_edges) {
                out.normal_dot[row] = 1.;
                continue;
            }
            if (!in.faces) {
                out.normal_dot[row] = 1.;
                out.material_boundary[row] = 0;
                continue;
            }
            const auto first = in.edge_face0[row], second = in.edge_face1[row];
            if (first < 0 || first >= in.faces || second < 0 || second >= in.faces) {
                invalid.store(true, std::memory_order_relaxed);
                continue;
            }
            const auto f = load(out.normals + 3*Wide(first));
            const auto s = load(out.normals + 3*Wide(second));
            // The pinned NumPy 2.3 einsum kernel for contiguous 3-wide
            // float64 rows reduces x and z before y. Preserve crease ties.
            const auto cosine = (f.x*s.x + f.z*s.z) + f.y*s.y;
            out.normal_dot[row] = cosine == 0. ? 0.
                                 : std::isnan(cosine) ? cosine : std::clamp(cosine, -1., 1.);
            const auto incidence = in.count_bytes == 4
                ? static_cast<const Index*>(in.edge_counts)[row]
                : static_cast<const Wide*>(in.edge_counts)[row];
            out.material_boundary[row] = incidence == 2 && in.face_material[first] != in.face_material[second];
        }
    }
    return invalid.load(std::memory_order_relaxed) ? 2 : 0;
}

#if defined(_MSC_VER)
#pragma float_control(pop)
#endif

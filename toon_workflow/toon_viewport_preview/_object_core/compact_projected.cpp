// SPDX-License-Identifier: GPL-3.0-or-later
// Exact column layout for the existing indexed affine perspective adapter.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

using I = std::int64_t;
using Small = std::int32_t;
using Checkpoint = int (__cdecl*)();
constexpr I check_stride = 16384;
constexpr double infinite = std::numeric_limits<double>::infinity();

extern "C" __declspec(dllexport) std::uint32_t compact_projected_abi() noexcept {
    return 1;
}

static bool valid_triangle(const double* a, const double* b, const double* c) noexcept {
    const double u[3]{b[0]-a[0], b[1]-a[1], b[2]-a[2]};
    const double v[3]{c[0]-a[0], c[1]-a[1], c[2]-a[2]};
    const double x = u[1]*v[2] - u[2]*v[1];
    const double y = u[2]*v[0] - u[0]*v[2];
    const double z = u[0]*v[1] - u[1]*v[0];
    return (x*x + y*y) + z*z > 0.0;
}

extern "C" __declspec(dllexport) I compact_projected_object(
        I vertices, I triangles, I offset, I fan_base, I domain, I source_object,
        double half_width, double half_height,
        const double* points, const I* input, const I* source_triangles,
        double* xy, double* depth, double* bounds,
        I* vertex_ids, I* support_ids, Small* domains, Small* objects, Small* originals,
        Checkpoint checkpoint) noexcept {
    I written = 0;
    for (I row = 0; row < triangles; ++row) {
        if (row % check_stride == 0 && checkpoint()) return -1;
        const I* triangle = input + row*3;
        const I original = source_triangles[row];
        if (original < 0 || original > std::numeric_limits<Small>::max()) return -2;
        for (I side = 0; side < 3; ++side) {
            if (triangle[side] < 0 || triangle[side] >= vertices) return -2;
        }
        const double* a = points + triangle[0]*3;
        const double* b = points + triangle[1]*3;
        const double* c = points + triangle[2]*3;
        if (!valid_triangle(a, b, c)) continue;
        const double* corners[3]{a, b, c};
        for (I side = 0; side < 3; ++side) {
            const I index = written*3 + side;
            const double* point = corners[side];
            // Identity matmul in the former path canonicalizes the zero depth.
            xy[index*2] = (point[0] + 1.0) * half_width;
            xy[index*2+1] = (point[1] + 1.0) * half_height;
            depth[index] = point[2] == 0.0 ? -0.0 : -point[2];
            vertex_ids[index] = offset + fan_base + row*3 + side;
            support_ids[index] = offset + triangle[side];
        }
        const double* pixels = xy + written*6;
        const double x0 = std::min({pixels[0], pixels[2], pixels[4]});
        const double x1 = std::max({pixels[0], pixels[2], pixels[4]});
        const double y0 = std::min({pixels[1], pixels[3], pixels[5]});
        const double y1 = std::max({pixels[1], pixels[3], pixels[5]});
        bounds[written*4] = std::nextafter(x0, -infinite);
        bounds[written*4+1] = std::nextafter(y0, -infinite);
        bounds[written*4+2] = std::nextafter(x1, infinite);
        bounds[written*4+3] = std::nextafter(y1, infinite);
        domains[written] = static_cast<Small>(domain);
        objects[written] = static_cast<Small>(source_object);
        originals[written] = static_cast<Small>(original);
        ++written;
    }
    return written;
}

extern "C" __declspec(dllexport) I compact_grid_csr(
        I rows, I nx, I ny, I limit, const I* selected, const I* x0, const I* x1,
        const I* y0, const I* y1, I* starts, I* cursor, I* items, Checkpoint checkpoint) noexcept {
    const I cells = nx*ny;
    for (I block = 0; block < cells; block += check_stride) {
        if (checkpoint()) return -1;
        std::fill(starts+block+1, starts+std::min(cells, block+check_stride)+1, 0);
    }
    starts[0] = 0;
    I visits = 0;
    for (I row = 0; row < rows; ++row) {
        if (row % check_stride == 0 && checkpoint()) return -1;
        if (x0[row] < 0 || x0[row] > x1[row] || x1[row] >= nx ||
            y0[row] < 0 || y0[row] > y1[row] || y1[row] >= ny ||
            selected[row] < 0 || (row && selected[row] <= selected[row-1])) return -2;
        for (I y = y0[row]; y <= y1[row]; ++y) {
            for (I x = x0[row]; x <= x1[row]; ++x) {
                if (++visits % check_stride == 0 && checkpoint()) return -1;
                if (visits > limit) return -2;
                ++starts[y*nx+x+1];
            }
        }
    }
    if (visits != limit) return -2;
    for (I cell = 0; cell < cells; ++cell) {
        if (cell % check_stride == 0 && checkpoint()) return -1;
        cursor[cell] = starts[cell];
        starts[cell+1] += starts[cell];
    }
    visits = 0;
    for (I row = 0; row < rows; ++row) {
        for (I y = y0[row]; y <= y1[row]; ++y) {
            for (I x = x0[row]; x <= x1[row]; ++x) {
                if (++visits % check_stride == 0 && checkpoint()) return -1;
                const I cell = y*nx+x;
                items[cursor[cell]++] = selected[row];
            }
        }
    }
    return visits;
}

// SPDX-License-Identifier: GPL-3.0-or-later

// The caller supplies the same camera-facing values as the original NumPy path.
extern "C" __declspec(dllexport) int compact_source_support(
        I triangles, I edges, double epsilon, const double* facing, const std::uint8_t* valid,
        const I* ranks, const std::int8_t* orientation, I* counts, Checkpoint checkpoint) noexcept {
    I* front = counts;
    I* positive = counts + edges;
    I* negative = counts + 2*edges;
    I* tangent = counts + 3*edges;
    I* degenerate = counts + 4*edges;
    for (I i = 0; i < triangles; ++i) {
        if (i % check_stride == 0 && checkpoint()) return -1;
        const double value = facing[i];
        if (!std::isfinite(value) || valid[i] > 1) return -2;
        const bool good = valid[i] != 0;
        const bool toward = value > epsilon;
        const int side = toward ? 1 : value < -epsilon ? -1 : 0;
        for (I corner = i*3; corner < i*3+3; ++corner) {
            const I rank = ranks[corner];
            const std::int8_t direction = orientation[corner];
            if (rank < 0 || rank >= edges || (direction != 1 && direction != -1)) return -2;
            if (!good) {
                ++degenerate[rank];
                continue;
            }
            front[rank] += toward;
            const int oriented = side * direction;
            if (oriented > 0) ++positive[rank];
            else if (oriented < 0) ++negative[rank];
            else ++tangent[rank];
        }
    }
    return 0;
}

// SPDX-License-Identifier: GPL-3.0-or-later
// Validate captured columns once and derive the diagnostics consumed by Object.
#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <emmintrin.h>

namespace {
using I = std::int64_t;

struct IntegerColumn {
    const void* values;
    I width;

    I get(I i) const noexcept {
        return width == 4 ? static_cast<const std::int32_t*>(values)[i] : static_cast<const I*>(values)[i];
    }

    bool valid() const noexcept { return values && (width == 4 || width == 8); }
};

struct Input {
    const double* world;
    const double* projected;
    const double* clips;
    const double* raw_normals;
    const double* face_facing;
    const I* triangles;
    const I* starts;
    const I* loops;
    const std::uint8_t* triangle_valid;
    IntegerColumn edges, loop_edges, materials, triangle_polygons;
    I vertices, edge_count, original, triangle_count, faces, loop_count;
};

struct Output {
    std::uint8_t* zero_edges;
    std::uint8_t* zero_faces;
    std::uint8_t* repeated_triangles;
    I material_max, fully_in_depth;
};

bool cancelled(const std::atomic<bool>* token) noexcept {
    return token && token->load(std::memory_order_relaxed);
}

bool range(I row,I count) noexcept { return row >= 0 && row < count; }

bool same_point(const double* points,I a,I b) noexcept {
    const auto* x = points+3*a;
    const auto* y = points+3*b;
    return x[0] == y[0] && x[1] == y[1] && x[2] == y[2];
}

bool metadata(const Input& in,Output& out,double near_plane,double far_plane,const std::atomic<bool>* token) noexcept {
    constexpr I max_rows = 4'194'304;
    if (std::fegetround()!=FE_TONEAREST || (_mm_getcsr()&0xe040) ||
        !in.world || !in.projected || !in.clips || !in.raw_normals || !in.face_facing || !in.triangles || !in.starts ||
        !in.loops || !in.triangle_valid || !in.edges.valid() || !in.loop_edges.valid() || !in.materials.valid() ||
        !in.triangle_polygons.valid() || !out.zero_edges || !out.zero_faces || !out.repeated_triangles ||
        !range(in.vertices,max_rows) || !range(in.edge_count,max_rows) || !range(in.original,in.edge_count+1) ||
        !range(in.triangle_count,max_rows) || !range(in.faces,max_rows) || !range(in.loop_count,max_rows) ||
        (in.faces ? in.starts[0] != 0 : in.loop_count != 0)) return false;
    bool fully_in_depth = in.vertices && in.triangle_count;
    for (I i=0;i<in.vertices;++i) {
        if (!(i%4096) && cancelled(token)) return false;
        const auto w = in.clips[4*i+3];
        fully_in_depth &= w > 0. && w >= near_plane && w <= far_plane;
    }
    for (I edge=0;edge<in.edge_count;++edge) {
        if (!(edge%4096) && cancelled(token)) return false;
        const auto a = in.edges.get(2*edge), b = in.edges.get(2*edge+1);
        if (!range(a,in.vertices) || !range(b,in.vertices)) return false;
        if (edge < in.original) out.zero_edges[edge] = same_point(in.projected,a,b);
    }
    I material_max = 0;
    for (I face=0;face<in.faces;++face) {
        if (!(face%2048) && cancelled(token)) return false;
        const auto a = in.starts[face], b = face+1 == in.faces ? in.loop_count : in.starts[face+1];
        const auto* raw = in.raw_normals+3*face;
        const auto* facing = in.face_facing+3*face;
        if (!range(a,in.loop_count) || b > in.loop_count || b < a || b-a < 3 || !std::isfinite(raw[0]) || !std::isfinite(raw[1]) ||
            !std::isfinite(raw[2]) || !std::isfinite(facing[2]) || facing[0] != 0. || facing[1] != 0.) return false;
        const auto material = in.materials.get(face);
        if (material < 0 || material > max_rows) return false;
        material_max = std::max(material_max,material);
        out.zero_faces[face] = facing[2]*facing[2] == 0.;
        for (I loop=a;loop<b;++loop) {
            if (!(loop%4096) && cancelled(token)) return false;
            const auto p = in.loops[loop], q = in.loops[loop+1 == b ? a : loop+1];
            const auto edge = in.loop_edges.get(loop);
            if (!range(edge,in.original) || !range(p,in.vertices) || !range(q,in.vertices)) return false;
            const auto first = in.edges.get(2*edge), second = in.edges.get(2*edge+1);
            if (!((first == p && second == q) || (first == q && second == p))) return false;
        }
    }
    for (I triangle=0;triangle<in.triangle_count;++triangle) {
        if (!(triangle%4096) && cancelled(token)) return false;
        const auto* vertices = in.triangles+3*triangle;
        const auto a = vertices[0], b = vertices[1], c = vertices[2];
        if (!range(a,in.vertices) || !range(b,in.vertices) || !range(c,in.vertices) ||
            !range(in.triangle_polygons.get(triangle),in.faces) || in.triangle_valid[triangle] > 1) return false;
        out.repeated_triangles[triangle] = !in.triangle_valid[triangle] &&
            (same_point(in.world,a,b) || same_point(in.world,b,c) || same_point(in.world,c,a));
    }
    out.material_max = material_max;
    out.fully_in_depth = fully_in_depth;
    return !cancelled(token);
}
}

extern "C" __declspec(dllexport) std::uint32_t toon_perspective_metadata_abi() noexcept { return 1; }

extern "C" __declspec(dllexport) int toon_perspective_metadata(
    const Input* inputs,Output* outputs,I count,double near_plane,double far_plane,I workers,
    const std::atomic<bool>* token) noexcept {
    if (cancelled(token)) return -1;
    if (!inputs || !outputs || count <= 0 || count > 4096 || workers <= 0 || workers > 24 ||
        !std::isfinite(near_plane) || !std::isfinite(far_plane) || near_plane <= 0. || far_plane <= near_plane) return 0;
    const auto threads = static_cast<int>(std::min(workers,count));
    std::atomic<bool> declined{false};
    #pragma omp parallel for schedule(dynamic,1) num_threads(threads) if(count>1)
    for (I i=0;i<count;++i) {
        if (!declined.load(std::memory_order_relaxed) && !metadata(inputs[i],outputs[i],near_plane,far_plane,token))
            declined.store(true,std::memory_order_relaxed);
    }
    if (cancelled(token)) return -1;
    return declined.load(std::memory_order_relaxed) ? 0 : 1;
}

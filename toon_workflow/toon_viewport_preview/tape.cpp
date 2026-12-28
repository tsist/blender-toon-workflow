// SPDX-License-Identifier: GPL-3.0-or-later
#include <mutex>
#include <cstring>
#include <numeric>
#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <emmintrin.h>
#include <limits>
#include <memory>
#include <vector>
#include <omp.h>

using I = std::int64_t;
namespace {
using Key = std::uint64_t;
struct MeshInput {
    const void* vertices;
    const void* captured;
    const void* original;
    const void* loop_edges;
    const I* keys;
    const I* counts;
    const I* inverse;
    const std::int8_t* directions;
    const std::uint8_t* valid;
    const double* facing;
    const double* face_facing;
    const std::uint8_t* face_valid;
    I vertex_count, captured_count, original_count, loop_count, key_count, triangles, faces;
    I vertex_width, captured_width, original_width, loop_width;
};

struct Camera {
    const double* view;
    const double* mvp;
    double near, far, width, height, epsilon;
    I orthographic, include_open, worker_count;
};

struct MeshStats {
    I candidates, silhouette, opened, original_candidates, virtual_candidates, both, rejected, clipped;
};

struct MeshView {
    const I* pairs;
    const I* originals;
    const std::uint8_t* silhouette;
    const std::uint8_t* both;
    const I* support;
    const std::uint8_t* parent_masks;
    const std::uint8_t* open_masks;
    const I* duplicates;
    const I* loose;
    const I* nonmanifold;
    const I* nonmanifold_pairs;
    const I* tangent_triangles;
    const I* tangent_faces;
    const double* world;
    const double* xy;
    const double* depth;
    const double* window;
    I rows, duplicate_count, loose_count, nonmanifold_count, nonmanifold_pair_count,
      tangent_triangle_count, tangent_face_count;
    MeshStats stats;
};

struct MeshOutput {
    std::vector<I> pairs, originals, support, duplicates, loose, nonmanifold, nonmanifold_pairs,
                   tangent_triangles, tangent_faces;
    std::vector<std::uint8_t> silhouette, both, parent_masks, open_masks;
    std::vector<double> world, xy, depth, window;
    MeshStats stats{};

    MeshView view() const noexcept {
        return {pairs.data(), originals.data(), silhouette.data(), both.data(), support.data(), parent_masks.data(),
                open_masks.data(), duplicates.data(), loose.data(), nonmanifold.data(), nonmanifold_pairs.data(),
                tangent_triangles.data(), tangent_faces.data(), world.data(), xy.data(), depth.data(), window.data(),
                static_cast<I>(originals.size()), static_cast<I>(duplicates.size()), static_cast<I>(loose.size()),
                static_cast<I>(nonmanifold.size()), static_cast<I>(nonmanifold_pairs.size()/2),
                static_cast<I>(tangent_triangles.size()), static_cast<I>(tangent_faces.size()), stats};
    }
};

struct Frame {
    explicit Frame(I n):meshes(static_cast<std::size_t>(n)) {}
    std::vector<MeshOutput> meshes;
};

thread_local const std::atomic<bool>* active_cancel = nullptr;

int __cdecl cancelled() noexcept {
    return active_cancel && active_cancel->load(std::memory_order_relaxed);
}

struct CancelScope {
    const std::atomic<bool>* before;
    explicit CancelScope(const std::atomic<bool>* address) noexcept :before(active_cancel) { active_cancel = address; }
    ~CancelScope() { active_cancel = before; }
};

bool normal_float_range(double value) noexcept {
    return value >= std::numeric_limits<float>::min() && value <= std::numeric_limits<float>::max();
}

struct PerspectiveFloatScope {
    static constexpr unsigned rounding_mask = 0x6000;
    static constexpr unsigned flush_subnormal_mask = 0x8040;
    static constexpr unsigned exception_masks = 0x1f80;
    const unsigned saved = _mm_getcsr();
    bool usable = false;
    bool changed = false;

    explicit PerspectiveFloatScope(const Camera& camera) noexcept {
        if (std::fegetround() != FE_TONEAREST || (saved & rounding_mask)) return;
        if (!(saved & flush_subnormal_mask)) {
            usable = true;
            return;
        }
        // Perspective's source classifications use supplied facing values and
        // only compute a depth window. A Float32-normal depth domain keeps the
        // Float64 window arithmetic away from underflow in either host mode.
        // Orthographic projection still uses the existing unsupported fallback.
        if (camera.orthographic || (saved & exception_masks) != exception_masks) return;
        _mm_setcsr(saved & ~flush_subnormal_mask);
        changed = true;
        // The perspective adapter's exact synthetic near plane is zero.
        // Test zero after restoring gradual underflow, so denormals decline.
        usable = (camera.near == 0. || normal_float_range(camera.near)) &&
                 normal_float_range(camera.far) && normal_float_range(camera.epsilon);
    }

    ~PerspectiveFloatScope() {
        if (changed) _mm_setcsr(saved);
    }
};

I index_at(const void* ptr, I width, I at) noexcept {
    return width == 4 ? static_cast<const std::int32_t*>(ptr)[at] : static_cast<const I*>(ptr)[at];
}

double coordinate(const MeshInput& m, I at) noexcept {
    return m.vertex_width == 4 ? static_cast<const float*>(m.vertices)[at] :
                                static_cast<const double*>(m.vertices)[at];
}

struct CapturedKey {
    Key key;
    std::uint32_t ordinal;
};

// Index captures in radix order, then merge once with the existing sorted
// triangle-edge keys. This one pass also identifies duplicate original edges.
bool radix(std::vector<CapturedKey>& data, Key maximum) {
    if (data.size() < 2048) {
        std::sort(data.begin(), data.end(), [](auto a, auto b) { return a.key < b.key; });
        return !cancelled();
    }
    constexpr unsigned width = 11, buckets = 1 << width;
    std::vector<CapturedKey> next(data.size());
    for (unsigned shift = 0; shift < 64 && (maximum >> shift); shift += width) {
        if (cancelled()) return false;
        std::array<std::uint32_t, buckets> offsets{};
        for (const auto item : data) ++offsets[(item.key >> shift) & (buckets - 1)];
        std::uint32_t prefix = 0;
        for (auto& offset : offsets) {
            const auto count = offset;
            offset = prefix;
            prefix += count;
        }
        for (const auto item : data) next[offsets[(item.key >> shift) & (buckets - 1)]++] = item;
        data.swap(next);
    }
    return !cancelled();
}

#include "types.inl"
enum class Clip { valid, empty, uncertain };

Clip depth_window(double a, double b, const Camera& camera, double* u) noexcept {
    const auto change = b - a;
    if (!(std::isfinite(a) && std::isfinite(b) && std::isfinite(change))) return Clip::uncertain;
    u[0] = 0.; u[1] = 1.;
    if (change == 0.) return camera.near <= a && a <= camera.far ? Clip::valid : Clip::empty;
    const auto x = (camera.near - a) / change, y = (camera.far - a) / change;
    if (!(std::isfinite(x) && std::isfinite(y))) return Clip::uncertain;
    u[0] = std::max(0., std::min(x,y));
    u[1] = std::min(1., std::max(x,y));
    return u[0] <= u[1] ? Clip::valid : Clip::empty;
}

double transformed(const double* xyz, const double* matrix_row) noexcept {
    return ((xyz[0] * matrix_row[0] + xyz[1] * matrix_row[1]) + xyz[2] * matrix_row[2]) + matrix_row[3];
}

bool source_row(const MeshInput& m, const Camera& c, MeshOutput& out, const Side& side,
                const std::vector<std::uint8_t>& silhouette, I rank, I a, I b, I original,
                bool require_normal_depths) {
    ++out.stats.candidates;
    if (original < 0) ++out.stats.virtual_candidates;
    else ++out.stats.original_candidates;
    const auto E = m.key_count;
    const auto positive = side.positive, negative = side.negative;
    const auto both = positive > 0 && negative > 0;
    out.stats.both += both;
    double end[2][3];
    for (int axis = 0; axis < 3; ++axis) {
        end[0][axis] = coordinate(m, 3 * a + axis);
        end[1][axis] = coordinate(m, 3 * b + axis);
    }
    const double z[2]{c.orthographic ? -transformed(end[0], c.view + 8) : -end[0][2],
                      c.orthographic ? -transformed(end[1], c.view + 8) : -end[1][2]};
    if (require_normal_depths && ((z[0] != 0. && !normal_float_range(std::abs(z[0]))) ||
                                  (z[1] != 0. && !normal_float_range(std::abs(z[1]))))) return false;
    double u[2];
    auto state = depth_window(z[0],z[1],c,u);
    if (state == Clip::uncertain) return false;
    if (state == Clip::empty) { ++out.stats.rejected; return true; }
    if (c.orthographic && u[0] == u[1]) return false;
    out.stats.clipped += u[0] != 0. || u[1] != 1.;
    if (c.orthographic) {
        for (int endpoint = 0; endpoint < 2; ++endpoint) {
            double world[3];
            for (int axis = 0; axis < 3; ++axis) {
                // Captured Float32 chords subtract in their original width,
                // before NumPy multiplies by the Float64 source parameter.
                const auto delta = m.vertex_width == 4 ?
                    static_cast<double>(static_cast<float>(end[1][axis])-static_cast<float>(end[0][axis])) :
                    end[1][axis]-end[0][axis];
                world[axis] = end[0][axis] + u[endpoint]*delta;
                if (!std::isfinite(world[axis])) return false;
            }
            const auto w = transformed(world,c.mvp+12);
            if (!(std::isfinite(w) && std::abs(w) > c.epsilon)) return false;
            const auto x = (transformed(world,c.mvp)/w+1.)*(c.width/2.);
            const auto y = (transformed(world,c.mvp+4)/w+1.)*(c.height/2.);
            const auto depth = z[0]+u[endpoint]*(z[1]-z[0]);
            if (!(std::isfinite(x) && std::isfinite(y) && std::isfinite(depth))) return false;
            out.world.insert(out.world.end(),world,world+3);
            out.xy.push_back(x); out.xy.push_back(y);
            out.depth.push_back(depth);
            out.window.push_back(u[endpoint]);
        }
    }
    out.pairs.push_back(a); out.pairs.push_back(b);
    out.originals.push_back(original);
    out.silhouette.push_back(silhouette[rank]);
    out.both.push_back(static_cast<std::uint8_t>(both));
    out.support.push_back(a <= b ? positive : negative);
    out.support.push_back(a <= b ? negative : positive);
    out.support.push_back(side.tangent);
    out.support.push_back(0);
    out.support.push_back(side.invalid);
    out.support.push_back(m.counts[rank]);
    return true;
}

#include "graph.inl"
bool empty_mesh(const MeshInput& m) noexcept {
    return m.vertex_count == 0 && m.captured_count == 0 && m.original_count == 0 &&
           m.loop_count == 0 && m.key_count == 0 && m.triangles == 0 && m.faces == 0;
}

bool valid_mesh(const MeshInput& m) noexcept {
    const auto supported = [](I width) { return width == 4 || width == 8; };
    if (!supported(m.vertex_width) || !supported(m.captured_width) ||
        !supported(m.original_width) || !supported(m.loop_width)) return false;
    if (empty_mesh(m)) return true;
    constexpr I max = 1'048'576;
    return m.vertex_count > 0 && m.vertex_count <= 3'037'000'499 &&
           m.captured_count >= 0 && m.captured_count <= 2*max &&
           m.original_count >= 0 && m.original_count <= m.captured_count && m.loop_count >= 0 && m.loop_count <= 3*max &&
           m.key_count > 0 && m.key_count <= 3*max && m.triangles > 0 && m.triangles <= max &&
           m.faces >= 0 && m.faces <= max && m.vertices && m.captured && m.original &&
           m.loop_edges && m.keys && m.counts && m.inverse && m.directions && m.valid && m.facing && m.face_facing && m.face_valid;
}
}

extern "C" __declspec(dllexport) std::uint32_t toon_object_source_columns_abi() noexcept { return 1; }

extern "C" __declspec(dllexport) void* toon_object_source_columns(
    const MeshInput* meshes,I count,const Camera* camera,const std::atomic<bool>* cancel,I* status) noexcept {
    if (!status) return nullptr;
    *status = 0;
    if (cancel && cancel->load(std::memory_order_relaxed)) { *status = -1; return nullptr; }
    if (!meshes || !camera || count <= 0 || count > 4096 || camera->worker_count <= 0 ||
        !camera->view || !camera->mvp || camera->orthographic < 0 || camera->orthographic > 1 ||
        camera->include_open < 0 || camera->include_open > 1 || !std::isfinite(camera->near) ||
        !std::isfinite(camera->far) || camera->near >= camera->far ||
        !std::isfinite(camera->width) || camera->width <= 0. || !std::isfinite(camera->height) ||
        camera->height <= 0. || !std::isfinite(camera->epsilon) || camera->epsilon <= 0.) return nullptr;
    I extent = 0;
    for (I i=0;i<count;++i) {
        if (!valid_mesh(meshes[i])) return nullptr;
        extent += meshes[i].key_count + meshes[i].captured_count;
        if (extent > 2'500'000) return nullptr;
    }
    try {
        auto frame = std::make_unique<Frame>(count);
        std::atomic<bool> failed{false};
        const auto workers = static_cast<int>(std::min<I>({count,camera->worker_count,8,omp_get_max_threads()}));
        #pragma omp parallel for num_threads(workers) schedule(dynamic,1) if(count>1)
        for (I i=0;i<count;++i) {
            if (failed.load(std::memory_order_relaxed)) continue;
            // An evaluated Geometry Nodes object may have no geometry in this
            // view. Keep its slot and empty masks for the original mesh IDs.
            if (empty_mesh(meshes[i])) continue;
            const CancelScope scope(cancel);
            try {
                const PerspectiveFloatScope floating(*camera);
                if (cancelled() || !floating.usable ||
                    !collect_one(meshes[i],*camera,frame->meshes[i],floating.changed,i))
                    failed.store(true,std::memory_order_relaxed);
            } catch (...) { failed.store(true,std::memory_order_relaxed); }
        }
        if (cancel && cancel->load(std::memory_order_relaxed)) { *status = -1; return nullptr; }
        if (failed.load(std::memory_order_relaxed)) return nullptr;
        *status = 1;
        return frame.release();
    } catch (...) { return nullptr; }
}

extern "C" __declspec(dllexport) int toon_object_source_columns_view(
    void* handle,I item,MeshView* out) noexcept {
    if (!handle || !out || item < 0) return 0;
    const auto& meshes = static_cast<const Frame*>(handle)->meshes;
    if (static_cast<std::size_t>(item) >= meshes.size()) return 0;
    *out = meshes[item].view();
    return 1;
}

extern "C" __declspec(dllexport) void toon_object_source_columns_close(void* handle) noexcept {
    delete static_cast<Frame*>(handle);
}

#include "endpoints.inl"

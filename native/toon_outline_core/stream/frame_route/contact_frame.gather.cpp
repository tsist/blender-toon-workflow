// SPDX-License-Identifier: GPL-3.0-or-later
// Own one qualified contact frame from the world intersection packet through phase and paint.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace {
using I = std::int64_t;
using V = std::array<double, 3>;

struct Input {
    const double* world;
    const I* pairs;
    const double* triangles;
    const double* projection;
    I contacts, triangle_count;
    double width, height;
};

struct Contact {
    double clip[2][4];
    double xy[2][2];
    double bary[2][2][3];
    double overshoot[2];
    std::uint8_t valid;     // 1 projection, 2 and 4 the two support triangles.
};

struct Owner {
    std::vector<Contact> rows;
    std::vector<std::uint8_t> paint_stable;
    explicit Owner(I count) : rows(static_cast<std::size_t>(count)), paint_stable(rows.size()) {}
};

struct View {
    const Contact* rows;
    I count;
};

constexpr I contact_limit = 100'000;
constexpr I triangle_limit = 4'000'000;

bool cancelled(const std::atomic<bool>* flag) noexcept {
    return flag && flag->load(std::memory_order_relaxed);
}

V sub(const double* a, const double* b) noexcept {
    return {a[0]-b[0], a[1]-b[1], a[2]-b[2]};
}

double dot(const V& a, const V& b) noexcept {
    // The pinned x64 NumPy einsum accumulator combines lanes 0 and 2 first.
    // The detached replay qualifies each accepted support before using it.
    return (a[0]*b[0] + a[2]*b[2]) + a[1]*b[1];
}

bool project(const Input& in, const double* world, Contact& out) noexcept {
    for (int e = 0; e < 2; ++e) {
        const auto* point = world + 3*e;
        auto* clip = out.clip[e];
        for (int q = 0; q < 4; ++q) {
            const auto* coeff = in.projection + 4*q;
            clip[q] = ((point[0]*coeff[0]+point[1]*coeff[1])+point[2]*coeff[2])+coeff[3];
            if (!std::isfinite(clip[q])) return false;
        }
        if (!(clip[3] > 0.)) return false;
        out.xy[e][0] = (clip[0]/clip[3]+1.)*in.width*.5;
        out.xy[e][1] = (clip[1]/clip[3]+1.)*in.height*.5;
        if (!std::isfinite(out.xy[e][0]) || !std::isfinite(out.xy[e][1])) return false;
    }
    return true;
}

bool barycentric(const double* world, const double* t, double (&output)[2][3], double& overshoot, bool& stable) noexcept {
    const auto e = sub(t+3,t), f = sub(t+6,t);
    const double ee = dot(e,e), ff = dot(f,f), ef = dot(e,f);
    const double scale = ee*ff;
    const double denom = scale-ef*ef;
    // The denominator is a subtraction of two close products for a skinny
    // support triangle. Only the new paint consumer uses this conservative
    // condition screen. Preserve the legacy validity bit and weight values.
    stable = std::isnormal(scale) && std::isnormal(denom) && denom > scale * 0x1p-24;
    if (!(denom > 0.) || !std::isfinite(denom)) return false;
    overshoot = 0.;
    for (int i = 0; i < 2; ++i) {
        const auto r = sub(world+3*i,t);
        const auto er = dot(r,e), fr = dot(r,f);
        const auto u = (ff*er-ef*fr)/denom, v = (ee*fr-ef*er)/denom;
        double weights[]{(1.-u)-v,u,v};
        for (double& w : weights) {
            if (!std::isfinite(w)) return false;
            overshoot = std::max({overshoot, -w, w-1.});
            w = std::clamp(w,0.,1.);
        }
        const auto sum = ((0.+weights[0])+weights[1])+weights[2];
        if (!(sum > 0.) || !std::isfinite(sum)) return false;
        for (int w = 0; w < 3; ++w) output[i][w] = weights[w]/sum;
    }
    return true;
}
}

extern "C" __declspec(dllexport) int toon_contact_frame_submit(
    const Input* in, const std::atomic<bool>* cancel, Owner** published) noexcept {
    if (!published) return -1;
    *published = nullptr;
    if (!in || in->contacts < 0 || in->contacts > contact_limit || in->triangle_count < 0
        || in->triangle_count > triangle_limit || !(in->width > 0.) || !(in->height > 0.)
        || !std::isfinite(in->width) || !std::isfinite(in->height) || !in->projection
        || (in->contacts && (!in->world || !in->pairs || !in->triangles))) return -1;
    if (cancelled(cancel)) return -7;
    try {
        auto owner = std::make_unique<Owner>(in->contacts);
        for (I i = 0; i < in->contacts; ++i) {
            if ((i & 255) == 0 && cancelled(cancel)) return -7;
            auto& row = owner->rows[static_cast<std::size_t>(i)];
            const auto* world = in->world + 6*i;
            row.valid = project(*in, world, row) ? 1 : 0;
            for (int side = 0; side < 2; ++side) {
                const auto triangle = in->pairs[2*i+side];
                if (triangle < 0 || triangle >= in->triangle_count) return -2;
                bool stable = false;
                if (barycentric(world, in->triangles+9*triangle, row.bary[side], row.overshoot[side], stable)) {
                    row.valid = static_cast<std::uint8_t>(row.valid | (2 << side));
                    if (stable)
                        owner->paint_stable[static_cast<std::size_t>(i)] |= static_cast<std::uint8_t>(1u << side);
                }
            }
        }
        if (cancelled(cancel)) return -7;
        *published = owner.release();
        return 0;
    } catch (...) {
        return -6;
    }
}

extern "C" __declspec(dllexport) int toon_contact_frame_read(const Owner* owner, View* out) noexcept {
    if (!owner || !out) return -1;
    out->rows = owner->rows.data();
    out->count = static_cast<I>(owner->rows.size());
    return 0;
}

extern "C" __declspec(dllexport) void toon_contact_frame_release(Owner* owner) noexcept {
    delete owner;
}

// SPDX-License-Identifier: GPL-3.0-or-later
// Append to contact_frame.cpp in the single DLL; the original ABI is unchanged.
namespace {
struct ContactGather {
    const I* indices;
    const std::int8_t* sides;
    double* xy;
    double* w;
    double* weights;
    double* overshoot;
    std::uint8_t* valid;
    I rows;
    std::uint32_t fields;
};

constexpr std::uint32_t phase_columns = 1;
constexpr std::uint32_t paint_columns = 2;

bool valid_gather(const ContactGather& query) noexcept {
    return query.rows >= 0 && query.rows <= contact_limit && query.fields && !(query.fields & ~3u) &&
        (!query.rows || (query.indices && query.valid &&
            (!(query.fields & phase_columns) || (query.xy && query.w)) &&
            (!(query.fields & paint_columns) || (query.sides && query.weights && query.overshoot))));
}

void gather_projection(const Contact& row, ContactGather const& query, I i, std::uint8_t& qualified) noexcept {
    const bool usable = (row.valid & phase_columns) != 0;
    for (int endpoint = 0; endpoint < 2; ++endpoint) {
        auto* xy = query.xy + 4*i + 2*endpoint;
        if (usable) std::copy_n(row.xy[endpoint], 2, xy);
        else std::fill_n(xy, 2, 0.);
        query.w[2*i + endpoint] = usable ? row.clip[endpoint][3] : 0.;
    }
    if (usable) qualified |= phase_columns;
}

void gather_support(const Contact& row, std::uint8_t stable,
                    ContactGather const& query, I i, std::uint8_t& qualified) noexcept {
    const auto side = query.sides[i];
    const bool usable = (stable & (1u << side)) != 0 && (row.valid & (paint_columns << side)) != 0;
    for (int endpoint = 0; endpoint < 2; ++endpoint) {
        auto* weights = query.weights + 6*i + 3*endpoint;
        if (usable) std::copy_n(row.bary[side][endpoint], 3, weights);
        else std::fill_n(weights, 3, 0.);
    }
    query.overshoot[i] = usable ? row.overshoot[side] : 0.;
    if (usable) qualified |= paint_columns;
}
}

extern "C" __declspec(dllexport) int toon_contact_frame_gather(
    const Owner* owner, const ContactGather* query, const std::atomic<bool>* cancel) noexcept {
    if (!owner || !query || !valid_gather(*query)) return -1;
    if (cancelled(cancel)) return -7;
    const auto available = static_cast<I>(owner->rows.size());
    for (I i = 0; i < query->rows; ++i) {
        if ((i & 255) == 0 && cancelled(cancel)) return -7;
        if (query->indices[i] < 0 || query->indices[i] >= available ||
            ((query->fields & paint_columns) && (query->sides[i] < 0 || query->sides[i] > 1)))
            return -2;
    }
    for (I i = 0; i < query->rows; ++i) {
        if ((i & 255) == 0 && cancelled(cancel)) return -7;
        const auto index = static_cast<std::size_t>(query->indices[i]);
        const auto& row = owner->rows[index];
        std::uint8_t valid = 0;
        if (query->fields & phase_columns) gather_projection(row, *query, i, valid);
        if (query->fields & paint_columns) gather_support(row, owner->paint_stable[index], *query, i, valid);
        query->valid[i] = valid;
    }
    // All caller-owned outputs are provisional until a successful return.
    return cancelled(cancel) ? -7 : 0;
}

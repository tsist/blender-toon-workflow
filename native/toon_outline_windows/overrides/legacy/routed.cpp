// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace {
using I = std::int64_t;

double interpolate(const double* pos, const double* values, I count, double x) noexcept {
    if (!count) return 1.;
    if (x <= pos[0]) return values[0];
    if (x >= pos[count - 1]) return values[count - 1];
    const I index = std::upper_bound(pos, pos + count, x) - pos - 1;
    if (x == pos[index]) return values[index];
    const double slope = (values[index + 1] - values[index]) / (pos[index + 1] - pos[index]);
    return slope * (x - pos[index]) + values[index];
}

struct Emit {
    double* world;
    double* width;
    double* alpha;
    I* source;
};

struct Clip {
    float* projected;
    double* world;
    float* width;
    float* alpha;
    I* kept;
};

struct Cut {
    I* ordinal;
    double* local;
    std::uint16_t* bits;
};

struct RouteColumn {
    const std::uint8_t* mask;
    I output;
    std::uint16_t bit;
};

struct GroupColumn {
    const std::uint8_t* membership;
    I first;
    I end;
    std::uint8_t whole;
};
}

extern "C" __declspec(dllexport) std::uint32_t routed_abi() noexcept { return 1; }

extern "C" __declspec(dllexport) void route_groups(
    I edges, I polygons, I groups, const GroupColumn* columns, const RouteColumn* routes,
    const I* counts, const I* face0, const I* face1, const std::uint8_t* facing,
    std::int32_t* owner, std::int8_t* side, std::uint16_t* outputs) noexcept {
    for (I group = 0; group < groups; ++group) {
        const auto& row = columns[group];
        if (row.first == row.end || (!row.whole && !row.membership)) continue;
        for (I i = 0; i < edges; ++i) {
            if (owner[i] >= 0) continue;
            const I a = face0[i], b = face1[i];
            const bool m0 = row.whole || (counts[i] > 0 && row.membership[a]);
            const bool m1 = row.whole || (counts[i] > 0 && row.membership[b]);
            if (!m0 && !m1) continue;
            bool admit = false;
            for (I ordinal = row.first; ordinal < row.end; ++ordinal) {
                const auto& route = routes[ordinal];
                if (!route.mask[i]) continue;
                admit = true;
                if (route.output >= 0) outputs[edges * route.output + i] |= route.bit;
            }
            if (admit) {
                owner[i] = static_cast<std::int32_t>(group);
                side[i] = static_cast<std::int8_t>((!m0 && m1) || (m1 && polygons && facing[b] && !facing[a]));
            }
        }
    }
}

extern "C" __declspec(dllexport) I prepare_solid(
    I count, const double* edge_extent, const double* clip_extent, const double* clip,
    const double* phase, double width, double height, double padding,
    I* selected, double* xy, double* alpha_w) noexcept {
    const double extent[2] = {1. + 2. * padding / width, 1. + 2. * padding / height};
    const double canvas[2] = {width, height};
    constexpr double eps = 512. * 2.220446049250313080847263336181640625e-16;
    I out = 0;
    for (I row = 0; row < count; ++row) {
        const double* xyzw = clip + 8 * row;
        const double* world_max = edge_extent + 3 * row;
        const double* clip_max = clip_extent + 4 * row;
        const double first_w = xyzw[3], last_w = xyzw[7];
        const double max_w = std::max(first_w, last_w);
        const double min_w = std::min(first_w, last_w);
        if (min_w < 1e-100 || max_w > 1e100) return -1;
        bool stable = *std::max_element(world_max, world_max + 3) < 1e100 &&
                      *std::max_element(clip_max, clip_max + 4) < 1e100 &&
                      min_w > std::max(eps * clip_max[3], 1e-100);
        const double depth_error = eps * (clip_max[2] + clip_max[3]);
        stable = stable && (first_w - std::abs(xyzw[2]) > depth_error) &&
                           (last_w - std::abs(xyzw[6]) > depth_error);
        for (int point = 0; point < 2; ++point) {
            const double w = xyzw[4 * point + 3];
            alpha_w[2 * row + point] = w / max_w;
            for (int axis = 0; axis < 2; ++axis) {
                const double value = xyzw[4 * point + axis];
                if (value != 0. && std::abs(value) < 1e-100) return -1;
                const double pixel = (value / w + 1.) * canvas[axis] * .5;
                if (!std::isfinite(pixel) || std::abs(pixel) > 3.4028234663852885981170418348451692544e38) return -1;
                xy[4 * row + 2 * point + axis] = pixel;
            }
        }
        bool outside = false;
        if (stable && phase[2 * row] >= 0. && phase[2 * row] <= 1. &&
                      phase[2 * row + 1] >= 0. && phase[2 * row + 1] <= 1.) {
            for (int axis = 0; axis < 2; ++axis) {
                const double error = eps * (extent[axis] * clip_max[3] + clip_max[axis]);
                for (int sign = -1; sign < 2; sign += 2) {
                    const double a = first_w * extent[axis] + sign * xyzw[axis];
                    const double b = last_w * extent[axis] + sign * xyzw[4 + axis];
                    outside = outside || (a < -error && b < -error);
                }
            }
        }
        if (!outside) selected[out++] = row;
    }
    return out;
}

extern "C" __declspec(dllexport) I emit_solid(
    I count, const I* sources, const double* edges, const double* clip, const double* phase,
    const double* width_map, const double* alpha_map, const double* positions, I knots,
    const double* width_positions, const double* widths, I nw,
    const double* alpha_positions, const double* alphas, I na,
    double width_scale, double alpha_scale, bool midpoint, I capacity, Emit output) noexcept {
    if (knots > 2048) return -1;
    I written = 0;
    for (I local = 0; local < count; ++local) {
        const I source = sources[local];
        const auto p = phase + 2 * source;
        const auto m = width_map + 2 * source;
        const auto a = alpha_map + 2 * source;
        const auto world = edges + 6 * source;
        const auto f = clip + 8 * source;
        const double w0 = f[3], w1 = f[7];
        const double delta_p = p[1] - p[0];
        std::array<double, 2050> cuts;
        I active = 1;
        cuts[0] = 0.;
        if (delta_p != 0.) {
            for (I knot = 0; knot < knots; ++knot) {
                const double q = (positions[knot] - p[0]) / delta_p;
                if (q > 0. && q < 1.) cuts[active++] = q;
            }
        }
        cuts[active++] = 1.;
        if (delta_p < 0. && active > 2) std::reverse(cuts.begin() + 1, cuts.begin() + active - 1);
        double previous=-1.;
        const I begin=written;
        auto emit = [&](double low, double high) {
            if (!(high > low)) return true;
            if (written == capacity) return false;
            output.source[written] = source;
            for (int endpoint = 0; endpoint < 2; ++endpoint) {
                // Only an identical end and start on this same parent.
                const double q = endpoint ? high : low;
                if (!endpoint && written>begin && low==previous && low>0.) {
                    output.width[2*written]=output.width[2*written-1];
                    output.alpha[2*written]=output.alpha[2*written-1];
                    std::copy_n(output.world+6*written-3,3,output.world+6*written);
                    continue;
                }
                const double u = w0 > 0. && w1 > 0. ? (q / w1) / ((1. - q) / w0 + q / w1) : q;
                const double curve_phase = p[0] + q * delta_p;
                output.width[2 * written + endpoint] = (m[0] + u * (m[1] - m[0])) *
                    interpolate(width_positions, widths, nw, curve_phase) * width_scale;
                output.alpha[2 * written + endpoint] = (a[0] + u * (a[1] - a[0])) *
                    interpolate(alpha_positions, alphas, na, curve_phase) * alpha_scale;
                for (int axis = 0; axis < 3; ++axis) {
                    output.world[6 * written + 3 * endpoint + axis] = world[axis] + u * (world[3 + axis] - world[axis]);
                }
            }
            previous=high;
            ++written;
            return true;
        };
        for (I cut = 1; cut < active; ++cut) {
            const double low = cuts[cut - 1], high = cuts[cut];
            if (midpoint) {
                const double middle = (low + high) * .5;
                if (!emit(low, middle) || !emit(middle, high)) return -2;
            } else if (!emit(low, high)) {
                return -2;
            }
        }
    }
    return written;
}

extern "C" __declspec(dllexport) I clip_solid(
    I count, const double* world, const double* width, const double* alpha,
    const double* clip, double canvas_w, double canvas_h, double padding, Clip output) noexcept {
    const double extents[3] = {1. + 2. * padding / canvas_w, 1. + 2. * padding / canvas_h, 1.};
    I kept = 0;
    for (I i = 0; i < count; ++i) {
        const auto f = clip + 8 * i;
        const auto xyz = world + 6 * i;
        double delta[4];
        for (int j = 0; j < 4; ++j) delta[j] = f[4 + j] - f[j];
        double lower = 0., upper = 1.;
        bool alive = true;
        for (int axis = 0; axis < 3; ++axis) {
            for (int sign = -1; sign < 2; sign += 2) {
                const double a = f[3] * extents[axis] + sign * f[axis];
                const double d = delta[3] * extents[axis] + sign * delta[axis];
                if (d == 0.) {
                    alive = alive && a >= 0.;
                    continue;
                }
                const double bound = -a / d;
                if (!std::isfinite(bound)) return -1;
                if (d > 0.) lower = lower > bound ? lower : bound;
                if (d < 0.) upper = upper < bound ? upper : bound;
            }
        }
        if (!alive || upper < lower) continue;
        const double bounds[2] = {lower, upper};
        const double w[2] = {f[3] + delta[3] * lower, f[3] + delta[3] * upper};
        if (w[0] <= 0. || w[1] <= 0.) continue;
        output.kept[kept] = i;
        for (int endpoint = 0; endpoint < 2; ++endpoint) {
            const double u = bounds[endpoint];
            const double denom = (1. - u) * f[3] + u * f[7];
            const double screen = denom != 0. ? u * f[7] / denom : u;
            for (int axis = 0; axis < 3; ++axis) {
                const double value = (f[axis] + delta[axis] * u) / w[endpoint];
                const double pixel = axis >= 2 ? value : (value + 1.) * (axis == 0 ? canvas_w : canvas_h) * .5;
                output.projected[6 * kept + 3 * endpoint + axis] = static_cast<float>(pixel);
                output.world[6 * kept + 3 * endpoint + axis] = xyz[axis] + u * (xyz[3 + axis] - xyz[axis]);
            }
            output.width[2 * kept + endpoint] = static_cast<float>(width[2 * i] + screen * (width[2 * i + 1] - width[2 * i]));
            output.alpha[2 * kept + endpoint] = static_cast<float>(alpha[2 * i] + screen * (alpha[2 * i + 1] - alpha[2 * i]));
        }
        ++kept;
    }
    return kept;
}

extern "C" __declspec(dllexport) I cut_ordered(
    I count, const std::uint16_t* bits, const I* owner, const double* parent_u,
    const I* outline_offsets, const double* outline_bounds,
    const I* object_offsets, const double* object_bounds, I capacity, Cut output) noexcept {
    I written = 0;
    for (I row = 0; row < count; ++row) {
        const auto regular = static_cast<std::uint16_t>(bits[row] & 0xfffc);
        const auto mapped = owner[row];
        auto emit = [&](double low, double high, std::uint16_t mask) {
            if (written == capacity) return false;
            output.ordinal[written] = row;
            output.local[2 * written] = low;
            output.local[2 * written + 1] = high;
            output.bits[written++] = mask;
            return true;
        };
        if (regular && !emit(0., 1., regular)) return -1;
        if (mapped < 0) continue;
        const double lo = parent_u[2 * row], hi = parent_u[2 * row + 1];
        const double change = hi - lo;
        if (change <= 0.) continue;
        for (std::uint16_t bit = 1; bit < 3; ++bit) {
            if (!(bits[row] & bit)) continue;
            const I* offsets = bit == 1 ? outline_offsets : object_offsets;
            const double* bounds = bit == 1 ? outline_bounds : object_bounds;
            for (I span = offsets[mapped]; span < offsets[mapped + 1]; ++span) {
                const double a = bounds[2 * span] > lo ? bounds[2 * span] : lo;
                const double b = bounds[2 * span + 1] < hi ? bounds[2 * span + 1] : hi;
                if (b > a && !emit((a - lo) / change, (b - lo) / change, bit)) return -1;
            }
        }
    }
    return written;
}

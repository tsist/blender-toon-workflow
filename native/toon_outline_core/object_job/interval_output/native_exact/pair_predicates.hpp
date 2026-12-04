// SPDX-License-Identifier: GPL-3.0-or-later
// Include after the frozen native interval kernel. Fast pair geometry and
// category aggregation keep their existing floating-point contracts.
#include "../../ortho_frame_job/primitives.hpp"
#include <array>
#include <cstring>

namespace {
using ExactResidualStats = toon::outline::ortho::CoverageExactStats;

namespace residual_exact {
// Each element is a nonoverlapping binary64 expansion term, ordered from the
// least significant to the most significant. Failure is a request for the
// existing unbounded rational path.
struct Expansion {
    std::array<double, 128> terms;
    std::size_t count = 0;

    Expansion() noexcept = default;
    Expansion(const Expansion& other) noexcept :count(other.count) {
        std::copy_n(other.terms.data(), count, terms.data());
    }

    bool add(double scalar) noexcept {
        std::size_t written = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const auto term = terms[i];
            const auto sum = scalar + term;
            if (!std::isfinite(sum)) return false;
            const auto after = sum - scalar;
            const auto error = (scalar - (sum - after)) + (term - after);
            if (error != 0.) terms[written++] = error;
            scalar = sum;
        }
        if (scalar != 0.) {
            if (written == terms.size()) return false;
            terms[written++] = scalar;
        }
        count = written;
        return true;
    }

    bool add_product(double a, double b) noexcept {
        if (a == 0. || b == 0.) return true;
        const auto value = a * b;
        // In this range the exact residual of two normal binary64 operands
        // cannot underflow. Exceptional magnitudes need the rational path.
        if (!(std::abs(value) >= 0x1p-890 && std::abs(value) <= 0x1p890)) return false;
        return add(std::fma(a, b, -value)) && add(value);
    }

    bool add_scaled(const Expansion& other, double scale) noexcept {
        for (std::size_t i = 0; i < other.count; ++i) {
            if (!add_product(other.terms[i], scale)) return false;
        }
        return true;
    }

    bool add_multiplied(const Expansion& left, const Expansion& right, double sign = 1.) noexcept {
        for (std::size_t i = 0; i < right.count; ++i) {
            if (!add_scaled(left, sign * right.terms[i])) return false;
        }
        return true;
    }

    int sign() const noexcept {
        return count == 0 ? 0 : terms[count - 1] < 0. ? -1 : 1;
    }

    double estimate() const noexcept {
        double value = 0.;
        for (std::size_t i = 0; i < count; ++i) value += terms[i];
        return value;
    }
};

bool subtract(double a, double b, Expansion& out) noexcept {
    return std::isfinite(a) && std::isfinite(b) && out.add(a) && out.add(-b);
}

struct ExactVector {
    Expansion x, y;
};

bool difference(Point a, Point b, ExactVector& out) noexcept {
    return subtract(a.x, b.x, out.x) && subtract(a.y, b.y, out.y);
}

bool cross(const ExactVector& a, const ExactVector& b, Expansion& out) noexcept {
    return out.add_multiplied(a.x, b.y) && out.add_multiplied(a.y, b.x, -1.);
}

bool even_binary64(double value) noexcept {
    std::uint64_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return !(bits & 1);
}

bool rounded_ratio(const Expansion& numerator, const Expansion& denominator, double& result) noexcept {
    const auto denominator_sign = denominator.sign();
    if (denominator_sign == 0) return false;
    if (numerator.sign() == 0) {
        result = 0.;
        return true;
    }
    auto guess = numerator.estimate() / denominator.estimate();
    // The estimate need only locate the answer. Test exact midpoint signs
    // using expansions for ties-to-even; never publish an uncertified ratio.
    for (int attempt = 0; attempt < 4; ++attempt) {
        if (!std::isnormal(guess)) return false;
        const auto low = std::nextafter(guess, -infinity);
        const auto high = std::nextafter(guess, infinity);
        const auto half_lo = (guess - low) * .5;
        const auto half_hi = (high - guess) * .5;
        if (!(half_lo > 0. && half_hi > 0. && std::isfinite(high) && std::isfinite(low))) return false;
        auto left = numerator;
        if (!left.add_scaled(denominator, -guess)) return false;
        auto right = left;
        if (!left.add_scaled(denominator, half_lo) || !right.add_scaled(denominator, -half_hi)) return false;
        const auto below = left.sign() * denominator_sign;
        const auto above = right.sign() * denominator_sign;
        if (below < 0 || (below == 0 && !even_binary64(guess))) {
            guess = low;
        } else if (above > 0 || (above == 0 && !even_binary64(guess))) {
            guess = high;
        } else {
            result = guess;
            return true;
        }
    }
    return false;
}

bool determinant(Point a, Point b, Point c, Expansion& value) noexcept {
    ExactVector ab, ac;
    return difference(b, a, ab) && difference(c, a, ac) && cross(ab, ac, value);
}

bool rounded_cross(Point a, Point b, Point c, double& value) noexcept {
    Expansion exact, one;
    return one.add(1.) && determinant(a, b, c, exact) && rounded_ratio(exact, one, value);
}

bool rounded_gap(Point a, Point b, Point c, Point p, const double* target, double source,
                 double& value) noexcept {
    Expansion det, u, v, dz0, dz1, dz2, numerator;
    ExactVector ab, ac, ap;
    return difference(b, a, ab) && difference(c, a, ac) && difference(p, a, ap) &&
           cross(ab, ac, det) && cross(ap, ac, u) && cross(ab, ap, v) &&
           subtract(target[0], source, dz0) && subtract(target[1], target[0], dz1) &&
           subtract(target[2], target[0], dz2) && numerator.add_multiplied(dz0, det) &&
           numerator.add_multiplied(dz1, u) && numerator.add_multiplied(dz2, v) &&
           rounded_ratio(numerator, det, value);
}

int solve_pair(const double* tri, const I* vertices, const double* z, const double* ends,
               const double* depths, const double* interval, double near_plane, double far_plane,
               double* output, std::uint8_t& exact_coefficients, ExactResidualStats& diagnostic) noexcept {
    const auto a = at(tri, 0), b = at(tri, 1), c = at(tri, 2);
    const auto ab = ::difference(b, a), ac = ::difference(c, a);
    auto det = ::cross(ab, ac);
    const auto force_exact = !cross_certain(ab, ac, det);
    if (force_exact) {
        if (!rounded_cross(a, b, c, det)) { ++diagnostic.arithmetic_fallback; return 2; }
        ++exact_coefficients;
        if (det == 0.) { ++diagnostic.zero_area; return 2; }
    }
    auto lo = interval[0], hi = interval[1];
    for (I k = 0; k < 3; ++k) {
        const auto next = (k + 1) % 3;
        const auto forward = vertices[k] < vertices[next];
        const auto left = at(tri, forward ? k : next), right = at(tri, forward ? next : k);
        const auto e = ::difference(right, left);
        const auto orientation = (forward ? 1. : -1.) * (det > 0. ? 1. : -1.);
        double f[2];
        for (I endpoint = 0; endpoint < 2; ++endpoint) {
            const auto p = at(ends, endpoint);
            const auto q = ::difference(p, left);
            auto value = ::cross(e, q);
            if (force_exact || !cross_certain(e, q, value)) {
                if (known_zero(left, right, p)) {
                    value = 0.;
                } else if (!rounded_cross(left, right, p, value)) {
                    ++diagnostic.arithmetic_fallback;
                    return 2;
                }
                ++exact_coefficients;
            }
            f[endpoint] = value * orientation;
        }
        bool live;
        if (!clip(f[0], f[1], lo, hi, live)) { ++diagnostic.uncertified_clip; return 2; }
        if (!live) return 0;
    }

    const auto da = z[1] - z[0], db = z[2] - z[0];
    const auto largest_depth = std::max({std::abs(z[0]), std::abs(z[1]), std::abs(z[2])});
    double gap[2];
    for (I endpoint = 0; endpoint < 2; ++endpoint) {
        const auto p = at(ends, endpoint);
        const auto ap = ::difference(p, a);
        const auto u = ::cross(ap, ac) / det, v = ::cross(ab, ap) / det;
        const auto t0 = z[0] - depths[endpoint], t1 = u * da, t2 = v * db;
        gap[endpoint] = (t0 + t1) + t2;
        const auto error = (256. * epsilon) * (((std::abs(t0) + std::abs(t1)) + std::abs(t2)) + largest_depth);
        if (force_exact || !(std::isfinite(gap[endpoint]) && std::isfinite(error) && std::abs(gap[endpoint]) > error)) {
            if (!rounded_gap(a, b, c, p, z, depths[endpoint], gap[endpoint])) {
                ++diagnostic.arithmetic_fallback;
                return 2;
            }
            ++exact_coefficients;
        }
    }
    const auto d0 = gap[0] + depths[0], d1 = gap[1] + depths[1];
    bool near_ok, far_ok;
    if (!clip(d0 - near_plane, d1 - near_plane, lo, hi, near_ok) ||
        !clip(far_plane - d0, far_plane - d1, lo, hi, far_ok)) {
        ++diagnostic.uncertified_clip;
        return 2;
    }
    if (!(near_ok && far_ok)) return 0;
    // Keep the established scalar diagnostic for a true same-depth conflict.
    if (gap[0] == 0. && gap[1] == 0.) { ++diagnostic.tied_depth; return 2; }
    output[0] = lo; output[1] = hi; output[2] = gap[0]; output[3] = gap[1];
    return 1;
}
}  // namespace residual_exact

int solve_with_exact_residual(const double* tri, const I* vertices, const double* z, const double* ends,
                              const double* depths, const double* interval, double near_plane, double far_plane,
                              double* output, std::uint8_t& exact_coefficients, ExactResidualStats* diagnostic) noexcept {
    const auto result = solve(tri, vertices, z, ends, depths, interval, near_plane, far_plane, output, exact_coefficients);
    if (result != 2 || !diagnostic) return result;
    ++diagnostic->attempted;
    exact_coefficients = 0;
    const auto repaired = residual_exact::solve_pair(tri, vertices, z, ends, depths, interval, near_plane, far_plane,
                                                     output, exact_coefficients, *diagnostic);
    if (repaired != 2) {
        ++diagnostic->solved;
        diagnostic->exact_coefficients += exact_coefficients;
    } else {
        ++diagnostic->rejected;
    }
    return repaired;
}
}

// SPDX-License-Identifier: GPL-3.0-or-later
// Generated from object_job/interval_output/native_exact/pair_predicates.hpp.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
namespace world_expansion {
constexpr auto infinity = std::numeric_limits<double>::infinity();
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

}

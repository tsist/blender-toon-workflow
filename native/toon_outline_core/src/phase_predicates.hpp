// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace toon_phase {

// An admitted binary64 value is a signed significand times an integer power
// of two. Expand products into integer limbs before adding so overflow,
// underflow and catastrophic cancellation cannot change the sign.
class ExactProducts {
public:
    void add(double left, double right, bool subtract = false) noexcept {
        const auto a = unpack(left);
        const auto b = unpack(right);
        if (!a.significand || !b.significand) return;
        const auto product = multiply(a.significand, b.significand);
        const auto shift = static_cast<unsigned>(a.exponent + b.exponent - minimum_exponent);
        const auto limb = std::size_t(shift / 64);
        const auto bit = shift % 64;
        const bool negative = (a.negative != b.negative) != subtract;
        auto& sum = negative ? negatives_ : positives_;
        if (!bit) {
            add_word(sum, limb, product.low);
            add_word(sum, limb + 1, product.high);
        } else {
            add_word(sum, limb, product.low << bit);
            add_word(sum, limb + 1, (product.high << bit) | (product.low >> (64 - bit)));
            add_word(sum, limb + 2, product.high >> (64 - bit));
        }
    }

    void cross(const double* a, const double* b) noexcept {
        if (a[0] == b[0] && a[1] == b[1]) return;
        add(a[0], b[1]);
        add(a[1], b[0], true);
    }

    int sign() const noexcept {
        for (auto i = positives_.size(); i > 0; --i) {
            if (positives_[i-1] != negatives_[i-1])
                return positives_[i-1] > negatives_[i-1] ? 1 : -1;
        }
        return 0;
    }

private:
    struct Binary64 { std::uint64_t significand; int exponent; bool negative; };
    struct Product { std::uint64_t low, high; };

    static constexpr int minimum_exponent = -2148;
    // Each product is less than 2^2048. A 100,000-source loop contributes at
    // most 400,000 products (<2^19). Full range needs under 4216 bits.
    using Limbs = std::array<std::uint64_t, 67>;
    Limbs positives_{};
    Limbs negatives_{};

    static Binary64 unpack(double value) noexcept {
        static_assert(sizeof(double) == sizeof(std::uint64_t) &&
                      std::numeric_limits<double>::is_iec559);
        std::uint64_t bits;
        std::memcpy(&bits, &value, sizeof bits);
        const auto exponent = static_cast<int>((bits >> 52) & 0x7ff);
        const auto fraction = bits & ((UINT64_C(1) << 52) - 1);
        return {fraction | (static_cast<std::uint64_t>(exponent != 0) << 52),
                exponent ? exponent - 1075 : -1074, (bits >> 63) != 0};
    }

    static Product multiply(std::uint64_t a, std::uint64_t b) noexcept {
        constexpr auto mask = UINT64_C(0xffffffff);
        const auto a0 = a & mask, a1 = a >> 32;
        const auto b0 = b & mask, b1 = b >> 32;
        const auto low = a0 * b0;
        const auto middle = a1 * b0 + (low >> 32);
        const auto upper = a0 * b1 + (middle & mask);
        return {(upper << 32) | (low & mask), a1 * b1 + (middle >> 32) + (upper >> 32)};
    }

    static void add_word(Limbs& sum, std::size_t index, std::uint64_t word) noexcept {
        while (word && index < sum.size()) {
            auto& destination = sum[index++];
            const auto previous = destination;
            destination += word;
            word = destination < previous;
        }
    }
};

inline bool points_against(double x, double y, double u, double v) noexcept {
    const double forward = x * u;
    const double backward = -y * v;
    // Rounding is monotonic: unequal rounded products decide their exact
    // ordering. Equal rounded products include cancellation and underflow.
    if (forward != backward) return forward < backward;
    if ((!x || !u) && (!y || !v)) return false;
    ExactProducts dot;
    dot.add(x, u);
    dot.add(y, v);
    return dot.sign() < 0;
}

} // namespace toon_phase

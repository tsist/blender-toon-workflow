// SPDX-License-Identifier: GPL-3.0-or-later
#include "world_exact.hpp"
#include "pair_expansion.hpp"

#include <cfenv>
#include <immintrin.h>

namespace toon::outline::world_exact {
namespace {

constexpr std::uint64_t max_triangles = 1'048'576;
constexpr std::uint64_t max_pairs = 20'000'000;
constexpr double max_coordinate = 1.e60;

struct Unqualified {};
struct Inconsistent {};

void require(bool complete) {
    if (!complete) throw Unqualified{};
}

struct Exact : world_expansion::Expansion {
    Exact() noexcept = default;
    explicit Exact(double value) { require(add(value)); }
    Exact(const Exact&) noexcept = default;
    Exact& operator=(const Exact& other) noexcept {
        if (this != &other) {
            count = other.count;
            std::copy_n(other.terms.data(), count, terms.data());
        }
        return *this;
    }

    void add_terms(const Exact& other, double sign) {
        for (std::size_t i = 0; i < other.count; ++i) require(add(sign * other.terms[i]));
    }
};

Exact operator+(Exact left, const Exact& right) {
    left.add_terms(right, 1.);
    return left;
}

Exact operator-(Exact left, const Exact& right) {
    left.add_terms(right, -1.);
    return left;
}

Exact operator-(const Exact& value) {
    Exact result;
    result.add_terms(value, -1.);
    return result;
}

Exact operator*(const Exact& left, const Exact& right) {
    Exact result;
    require(result.add_multiplied(left, right));
    return result;
}

using Vector = std::array<Exact, 3>;
using Triangle = std::array<Vector, 3>;

Vector operator-(const Vector& a, const Vector& b) {
    return {a[0]-b[0], a[1]-b[1], a[2]-b[2]};
}

Vector operator*(const Vector& a, const Exact& b) {
    return {a[0]*b, a[1]*b, a[2]*b};
}

Vector cross(const Vector& a, const Vector& b) {
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}

Exact dot(const Vector& a, const Vector& b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

bool zero(const Vector& value) {
    return std::all_of(value.begin(), value.end(), [](const auto& term) { return term.sign() == 0; });
}

Triangle read(const double* coordinates) {
    Triangle triangle;
    for (unsigned vertex = 0; vertex < 3; ++vertex) {
        const auto* values = coordinates + 3*vertex;
        triangle[vertex] = {Exact(values[0]), Exact(values[1]), Exact(values[2])};
    }
    return triangle;
}

bool shared_edge(const double* left, const double* right) {
    unsigned matches = 0;
    for (unsigned a = 0; a < 3; ++a) {
        const auto* p = left + 3*a;
        for (unsigned b = 0; b < 3; ++b) {
            if (std::equal(p, p+3, right+3*b)) {
                ++matches;
                break;
            }
        }
    }
    return matches >= 2;
}

// A closed plane slice consists of at most two points. Coordinates are retained
// as numerator and a shared positive denominator until the output boundary.
struct Point {
    Vector numerator;
    Exact denominator;
};

struct Slice {
    std::array<Point, 2> points;
    unsigned count = 0;

    void append(const Point& point) {
        if (count == points.size()) throw Inconsistent{};
        points[count++] = point;
    }
};

Point cross_plane(const Vector& a, const Vector& b, const Exact& da, const Exact& db) {
    if (da.sign() < 0) return cross_plane(b, a, db, da);
    return {b*da-a*db, da-db};
}

int compare_axis(const Point& a, const Point& b, unsigned axis) {
    return (a.numerator[axis]*b.denominator - b.numerator[axis]*a.denominator).sign();
}

Slice slice(const Triangle& triangle, const Vector& normal, const Vector& origin, unsigned axis) {
    std::array<Exact, 3> distances;
    Slice out;
    for (unsigned vertex = 0; vertex < 3; ++vertex) {
        distances[vertex] = dot(normal, triangle[vertex]-origin);
        if (!distances[vertex].sign()) out.append({triangle[vertex], Exact(1.)});
    }
    for (unsigned left = 0; left < 3; ++left) {
        const auto right = (left+1)%3;
        if (distances[left].sign()*distances[right].sign() < 0) {
            out.append(cross_plane(triangle[left], triangle[right], distances[left], distances[right]));
        }
    }
    if (out.count == 2 && compare_axis(out.points[0], out.points[1], axis) > 0)
        std::swap(out.points[0], out.points[1]);
    return out;
}

std::uint8_t support_mask(const Point& endpoint, const Triangle& triangle, const Vector& normal) {
    std::array<Vector, 3> relative;
    for (unsigned vertex = 0; vertex < 3; ++vertex) {
        relative[vertex] = endpoint.numerator - triangle[vertex]*endpoint.denominator;
        if (zero(relative[vertex])) return static_cast<std::uint8_t>(1u << vertex);
    }
    if (dot(normal, relative[0]).sign()) throw Inconsistent{};

    std::uint8_t mask = 7;
    for (unsigned left = 0; left < 3; ++left) {
        const auto right = (left+1)%3;
        const auto boundary = cross(triangle[right] - triangle[left], relative[left]);
        const auto side = dot(normal, boundary).sign();
        if (side < 0) throw Inconsistent{};
        if (side == 0) mask = static_cast<std::uint8_t>((1u << left) | (1u << right));
    }
    return mask;
}

Kind construct(const double* left, const double* right, unsigned axis, Result& result) {
    const auto a = read(left);
    const auto b = read(right);
    const auto normal_a = cross(a[1]-a[0], a[2]-a[0]);
    const auto normal_b = cross(b[1]-b[0], b[2]-b[0]);
    if (zero(normal_a) || zero(normal_b)) return Kind::degenerate;
    const auto direction = cross(normal_a, normal_b);
    if (zero(direction)) return dot(normal_a, b[0]-a[0]).sign() ? Kind::none : Kind::coplanar;
    if (shared_edge(left, right)) return Kind::shared_edge;
    if (!direction[axis].sign()) {
        // Stable exact-oracle lexicographic order if the requested approximate
        // axis has no exact variation on the line.
        axis = static_cast<unsigned>(std::find_if(direction.begin(), direction.end(),
            [](const auto& term) { return term.sign() != 0; }) - direction.begin());
    }

    const auto cut_a = slice(a, normal_b, b[0], axis);
    const auto cut_b = slice(b, normal_a, a[0], axis);
    if (!cut_a.count || !cut_b.count) return Kind::none;
    const auto& low_a = cut_a.points[0];
    const auto& low_b = cut_b.points[0];
    const auto& high_a = cut_a.points[cut_a.count-1];
    const auto& high_b = cut_b.points[cut_b.count-1];
    const auto& low = compare_axis(low_a, low_b, axis) >= 0 ? low_a : low_b;
    const auto& high = compare_axis(high_a, high_b, axis) <= 0 ? high_a : high_b;
    const auto relation = compare_axis(low, high, axis);
    if (relation > 0) return Kind::none;
    if (relation == 0) return Kind::point;

    Result built{};
    for (unsigned endpoint = 0; endpoint < 2; ++endpoint) {
        const auto& point = endpoint == 0 ? low : high;
        built.masks[endpoint][0] = support_mask(point, a, normal_a);
        built.masks[endpoint][1] = support_mask(point, b, normal_b);
        for (unsigned coordinate = 0; coordinate < 3; ++coordinate)
            require(world_expansion::rounded_ratio(point.numerator[coordinate], point.denominator,
                                                   built.endpoints[endpoint][coordinate]));
    }
    if (std::equal(built.endpoints[0], built.endpoints[0]+3, built.endpoints[1]))
        return Kind::collapsed_binary64;
    result = built;
    return Kind::segment;
}

}

Kind solve(const double* left, const double* right, unsigned axis, Result& result) noexcept {
    if (!left || !right || axis > 2) return Kind::invalid_input;
    // Expansion error bounds and ratio certificates need round-to-nearest and
    // gradual underflow. MXCSR mask covers x64 DAZ and FTZ.
    const auto mxcsr = _mm_getcsr();
    if (std::fegetround() != FE_TONEAREST || (mxcsr & 0xe040)) return Kind::arithmetic_unqualified;
    for (const auto* triangle : {left, right}) {
        for (unsigned i = 0; i < 9; ++i) {
            const auto value = triangle[i];
            if (!std::isfinite(value)) return Kind::invalid_input;
            if (std::abs(value) > max_coordinate || (value != 0. && !std::isnormal(value)))
                return Kind::arithmetic_unqualified;
        }
    }
    try {
        return construct(left, right, axis, result);
    } catch (const Unqualified&) {
        return Kind::arithmetic_unqualified;
    } catch (const Inconsistent&) {
        return Kind::internal_inconsistency;
    }
}

}

extern "C" __declspec(dllexport) int toon_world_exact_resolve(
    const double* triangles, std::uint64_t triangle_count, const std::uint32_t* pairs,
    const std::uint8_t* axes, std::uint64_t count, const std::atomic<bool>* cancel,
    toon::outline::world_exact::Result* results) noexcept {
    using namespace toon::outline::world_exact;
    if (triangle_count > max_triangles || count > max_pairs ||
        (count && (!triangles || !pairs || !axes || !results))) return -1;
    for (std::uint64_t i = 0; i < count; ++i) {
        if (cancel && cancel->load(std::memory_order_relaxed)) return 1;
        const auto left = pairs[2*i];
        const auto right = pairs[2*i+1];
        if (left >= right || right >= triangle_count || axes[i] > 2) return -1;
        Result out{};
        out.kind = solve(triangles+9*left, triangles+9*right, axes[i], out);
        results[i] = out;
    }
    return 0;
}

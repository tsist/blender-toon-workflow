// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <chrono>
#include "../world_exact.hpp"
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

// Preserve the filter error bounds and endpoint feature identities on MSVC.
#pragma float_control(precise, on, push)

namespace {
using Index = std::uint32_t;
using Vec = std::array<double, 3>;
using Pair = std::array<Index, 2>;
using Masks = std::array<std::uint8_t, 4>;
namespace exact_world = toon::outline::world_exact;
using WorldClock = std::chrono::steady_clock;
constexpr auto first_exact_kind = static_cast<int>(exact_world::Kind::internal_inconsistency);
constexpr auto last_exact_kind = static_cast<int>(exact_world::Kind::degenerate);
using ExactCounts = std::array<std::uint64_t, last_exact_kind-first_exact_kind+1>;

constexpr Index max_triangles = 1'048'576;
constexpr Index max_candidates = 20'000'000;
constexpr Index max_visits = 100'000'000;
constexpr Index leaf_size = 4;
constexpr auto infinity = std::numeric_limits<double>::infinity();

struct Box {
    Vec lo{infinity, infinity, infinity};
    Vec hi{-infinity, -infinity, -infinity};
};

struct Triangle {
    std::array<Vec, 3> vertices;
    Vec normal;
    Box box;
};

struct MortonEntry {
    Index code;
    Index row;
};

struct Node {
    Box box;
    Index begin = 0;
    Index end = 0;
    Index left = 0;
    Index right = 0;

    bool is_leaf() const { return left == 0; }
    Index size() const { return end - begin; }
};

// Keep the columns separate for a zero-copy view while the job is alive.
struct Result {
    std::vector<Pair> pairs;
    std::vector<std::array<Vec, 2>> segments;
    std::vector<Masks> masks;
    std::vector<Pair> ambiguous;
    std::vector<std::uint8_t> ambiguous_axis;
    std::vector<std::int64_t> endpoints;
    std::uint64_t endpoint_count = 0;
    std::uint64_t topology_ready = 0;
    double topology_seconds = 0.;
    double exact_worker_seconds = 0.;
    ExactCounts exact{};
    std::uint64_t nodes = 0;
    std::uint64_t leaf_tests = 0;
    std::uint64_t candidates = 0;
};

struct Job {
    std::atomic<bool> cancelled{false};
    Result result;
};

struct ResultView {
    const Pair* pairs;
    const std::array<Vec, 2>* segments;
    const Masks* masks;
    const Pair* ambiguous;
    const std::uint8_t* ambiguous_axis;
    std::uint64_t segment_count;
    std::uint64_t ambiguous_count;
    std::uint64_t nodes;
    std::uint64_t leaf_tests;
    std::uint64_t candidates;
};

struct CompletedWorld {
    const std::int64_t* endpoints;
    std::uint64_t endpoint_count;
    std::uint64_t topology_ready;
    double topology_seconds;
    double exact_worker_seconds;
    ExactCounts exact;
};

Vec minus(const Vec& a, const Vec& b) {
    return {a[0]-b[0], a[1]-b[1], a[2]-b[2]};
}

Vec cross(const Vec& a, const Vec& b) {
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}

double dot(const Vec& a, const Vec& b) {
    return (a[0]*b[0] + a[1]*b[1]) + a[2]*b[2];
}

Vec interpolate(const Vec& a, const Vec& b, double parameter) {
    return {a[0]+parameter*(b[0]-a[0]), a[1]+parameter*(b[1]-a[1]),
            a[2]+parameter*(b[2]-a[2])};
}

void expand(Box& box, const Vec& point) {
    for (unsigned axis = 0; axis < 3; ++axis) {
        box.lo[axis] = std::min(box.lo[axis], point[axis]);
        box.hi[axis] = std::max(box.hi[axis], point[axis]);
    }
}

void join(Box& box, const Box& other) {
    expand(box, other.lo);
    expand(box, other.hi);
}

bool overlaps(const Box& a, const Box& b) {
    return a.lo[0] <= b.hi[0] && b.lo[0] <= a.hi[0]
        && a.lo[1] <= b.hi[1] && b.lo[1] <= a.hi[1]
        && a.lo[2] <= b.hi[2] && b.lo[2] <= a.hi[2];
}

Index spread_bits(Index value) {
    value = (value | value << 16) & 0x030000ff;
    value = (value | value << 8) & 0x0300f00f;
    value = (value | value << 4) & 0x030c30c3;
    return (value | value << 2) & 0x09249249;
}

Index morton_code(const Box& box, const Box& scene) {
    Index key = 0;
    for (unsigned axis = 0; axis < 3; ++axis) {
        const auto span = scene.hi[axis] - scene.lo[axis];
        const auto center = box.lo[axis] + (box.hi[axis] - box.lo[axis]) * .5;
        const auto unit = span > 0.0 ? (center - scene.lo[axis]) / span : 0.0;
        const auto clamped = std::clamp(unit * 1024.0, 0.0, 1023.0);
        key |= spread_bits(static_cast<Index>(clamped)) << axis;
    }
    return key;
}

struct TreeBuildCancelled {};

void check_tree_build(const std::atomic<bool>* token) {
    if (token && token->load(std::memory_order_relaxed)) throw TreeBuildCancelled{};
}

void radix_sort(std::vector<MortonEntry>& entries, const std::atomic<bool>* token = nullptr) {
    check_tree_build(token);
    std::vector<MortonEntry> temporary(entries.size());
    constexpr Index mask = 1023;
    for (unsigned shift = 0; shift < 30; shift += 10) {
        std::array<Index, 1024> starts{};
        for (std::size_t i = 0; i < entries.size(); ++i) {
            if ((i & 1023) == 0) check_tree_build(token);
            ++starts[(entries[i].code >> shift) & mask];
        }
        Index cursor = 0;
        for (auto& count : starts) {
            const auto old_count = count;
            count = cursor;
            cursor += old_count;
        }
        for (std::size_t i = 0; i < entries.size(); ++i) {
            if ((i & 1023) == 0) check_tree_build(token);
            const auto& entry = entries[i];
            temporary[starts[(entry.code >> shift) & mask]++] = entry;
        }
        temporary.swap(entries);
    }
}

Index build_node(std::vector<Node>& nodes, const std::vector<Triangle>& triangles,
                 const std::vector<MortonEntry>& order, Index begin, Index end,
                 const std::atomic<bool>* token = nullptr) {
    check_tree_build(token);
    const auto index = static_cast<Index>(nodes.size());
    nodes.emplace_back();
    auto& node = nodes[index];
    node.begin = begin;
    node.end = end;
    if (node.size() <= leaf_size) {
        for (Index row = begin; row < end; ++row) join(node.box, triangles[order[row].row].box);
        return index;
    }

    Index middle = begin + node.size() / 2;
    const auto first = order[begin].code;
    const auto last = order[end-1].code;
    // With identical Morton codes a median keeps the tree shallow. Otherwise
    // partition at the highest differing bit, unless the split is too skewed.
    if (first != last) {
        Index bit = 1;
        while (bit <= ((first ^ last) >> 1)) bit <<= 1;
        const auto split = std::partition_point(order.begin() + begin, order.begin() + end,
                                                [bit](const auto& entry) { return !(entry.code & bit); });
        const auto candidate = static_cast<Index>(split - order.begin());
        const auto guard = node.size() / 8;
        if (candidate > begin + guard && candidate < end - guard) middle = candidate;
    }
    const auto left = build_node(nodes, triangles, order, begin, middle, token);
    const auto right = build_node(nodes, triangles, order, middle, end, token);
    // Recursion can grow the vector, so reacquire by index.
    nodes[index].left = left;
    nodes[index].right = right;
    nodes[index].box = nodes[left].box;
    join(nodes[index].box, nodes[right].box);
    return index;
}

struct Cut {
    Vec low_point{};
    Vec high_point{};
    double low = infinity;
    double high = -infinity;
    std::uint8_t low_mask = 0;
    std::uint8_t high_mask = 0;

    void insert(const Vec& point, double coordinate, std::uint8_t mask) {
        if (coordinate < low) { low = coordinate; low_point = point; low_mask = mask; }
        if (coordinate > high) { high = coordinate; high_point = point; high_mask = mask; }
    }

    std::uint8_t mask_at(double coordinate) const {
        if (coordinate == low) return low_mask;
        if (coordinate == high) return high_mask;
        return low_mask | high_mask;
    }
};

Cut cut(const Triangle& triangle, const Vec& distance, unsigned axis) {
    Cut result;
    for (unsigned i = 0; i < 3; ++i) {
        if (distance[i] == 0.0) result.insert(triangle.vertices[i], triangle.vertices[i][axis],
                                             static_cast<std::uint8_t>(1u << i));
    }
    for (unsigned i = 0; i < 3; ++i) {
        const auto j = (i + 1) % 3;
        const auto a = distance[i];
        const auto b = distance[j];
        if ((a < 0.0 && b > 0.0) || (a > 0.0 && b < 0.0)) {
            const auto p = interpolate(triangle.vertices[i], triangle.vertices[j], a / (a-b));
            result.insert(p, p[axis], static_cast<std::uint8_t>((1u << i) | (1u << j)));
        }
    }
    return result;
}

bool same_side(const Vec& d) {
    return (d[0] > 0.0 && d[1] > 0.0 && d[2] > 0.0)
        || (d[0] < 0.0 && d[1] < 0.0 && d[2] < 0.0);
}

bool uncertain(const Cut& a, const Cut& b, bool shared) {
    if ((shared && (a.low == a.high || b.low == b.high)) || !a.low_mask || !b.low_mask) return false;
    const auto scale = std::max({1.0, std::abs(a.low), std::abs(a.high), std::abs(b.low), std::abs(b.high)});
    const auto guard = 64.0 * (std::nextafter(scale, infinity) - scale);
    const auto compare = [guard](double x, double y, const Vec& p, const Vec& q,
                                  std::uint8_t xm, std::uint8_t ym) {
        const bool corners = !(xm & (xm - 1)) && !(ym & (ym - 1));
        return std::abs(x-y) <= guard && (!corners || p != q);
    };
    return compare(a.low, b.low, a.low_point, b.low_point, a.low_mask, b.low_mask)
        || compare(a.low, b.high, a.low_point, b.high_point, a.low_mask, b.high_mask)
        || compare(a.high, b.low, a.high_point, b.low_point, a.high_mask, b.low_mask)
        || compare(a.high, b.high, a.high_point, b.high_point, a.high_mask, b.high_mask);
}

constexpr unsigned unknown_world_axis = 3;

bool product_may_underflow(double a, double b) {
    // Two operands at least sqrt(DBL_MIN) cannot underflow. Check the
    // exponents only for the rare product outside this quick bound.
    constexpr double normal_product_root = 0x1p-511;
    const auto x = std::abs(a), y = std::abs(b);
    if (x == 0. || y == 0. || std::min(x, y) >= normal_product_root) return false;
    return std::ilogb(x) + std::ilogb(y) < std::numeric_limits<double>::min_exponent - 1;
}

bool cross_may_underflow(const Vec& a, const Vec& b) {
    for (unsigned axis = 0; axis < 3; ++axis) {
        const auto j = (axis+1)%3, k = (axis+2)%3;
        if (product_may_underflow(a[j], b[k]) || product_may_underflow(a[k], b[j])) return true;
    }
    return false;
}

bool triangle_normal_may_underflow(const Triangle& t) {
    return cross_may_underflow(minus(t.vertices[1], t.vertices[0]),
                               minus(t.vertices[2], t.vertices[0]));
}

void intersect_exact(const Triangle& a, const Triangle& b, const Pair& key,
                     unsigned axis, Result& output) {
    const auto begin = WorldClock::now();
    std::array<double, 9> left{}, right{};
    for (unsigned i = 0; i < 3; ++i) {
        std::copy(a.vertices[i].begin(), a.vertices[i].end(), left.begin()+3*i);
        std::copy(b.vertices[i].begin(), b.vertices[i].end(), right.begin()+3*i);
    }
    exact_world::Result exact{};
    const auto kind = exact_world::solve(left.data(), right.data(), axis == unknown_world_axis ? 0u : axis, exact);
    const auto status = static_cast<int>(kind);
    ++output.exact[status-first_exact_kind];
    if (kind == exact_world::Kind::segment) {
        const Vec first{exact.endpoints[0][0], exact.endpoints[0][1], exact.endpoints[0][2]};
        const Vec last{exact.endpoints[1][0], exact.endpoints[1][1], exact.endpoints[1][2]};
        output.pairs.push_back(key);
        output.segments.push_back({first, last});
        output.masks.push_back({exact.masks[0][0], exact.masks[0][1], exact.masks[1][0], exact.masks[1][1]});
    } else if (status < 0) {
        output.ambiguous.push_back(key);
        output.ambiguous_axis.push_back(static_cast<std::uint8_t>(axis));
    }
    output.exact_worker_seconds += std::chrono::duration<double>(WorldClock::now()-begin).count();
}

void intersect(const Triangle& a, const Triangle& b, const Pair& key, Result& output) {
    const auto direction = cross(a.normal, b.normal);
    if (direction == Vec{}) {
        if (cross_may_underflow(a.normal, b.normal) || triangle_normal_may_underflow(a)
                || triangle_normal_may_underflow(b)) {
            intersect_exact(a, b, key, unknown_world_axis, output);
        }
        return;
    }

    Vec da{}, db{};
    bool shared_a[3]{}, shared_b[3]{};
    for (unsigned i = 0; i < 3; ++i) {
        for (unsigned j = 0; j < 3; ++j) {
            if (a.vertices[i] == b.vertices[j]) shared_a[i] = shared_b[j] = true;
        }
        da[i] = shared_a[i] ? 0.0 : dot(b.normal, minus(a.vertices[i], b.vertices[0]));
    }
    const auto count_a = shared_a[0] + shared_a[1] + shared_a[2];
    const auto count_b = shared_b[0] + shared_b[1] + shared_b[2];
    if ((count_a >= 2 && count_b >= 2) || same_side(da)) return;
    for (unsigned i = 0; i < 3; ++i) {
        db[i] = shared_b[i] ? 0.0 : dot(a.normal, minus(b.vertices[i], a.vertices[0]));
    }
    if (same_side(db)) return;

    unsigned axis = 0;
    for (unsigned i = 1; i < 3; ++i) {
        if (std::abs(direction[i]) > std::abs(direction[axis])) axis = i;
    }
    const auto ca = cut(a, da, axis);
    const auto cb = cut(b, db, axis);
    if (uncertain(ca, cb, count_a != 0)) {
        intersect_exact(a, b, key, axis, output);
        return;
    }
    const auto lo = std::max(ca.low, cb.low);
    const auto hi = std::min(ca.high, cb.high);
    if (!(hi > lo)) return;
    const auto span = ca.high - ca.low;
    const auto first = interpolate(ca.low_point, ca.high_point, (lo-ca.low) / span);
    const auto last = interpolate(ca.low_point, ca.high_point, (hi-ca.low) / span);
    if (first == last) return;
    output.pairs.push_back(key);
    output.segments.push_back({first, last});
    output.masks.push_back({ca.mask_at(lo), cb.mask_at(lo), ca.mask_at(hi), cb.mask_at(hi)});
}

template<class Task>
void run_threads(unsigned count, Task&& task) {
    std::vector<std::thread> threads;
    threads.reserve(count - 1);
    try {
        for (unsigned i = 1; i < count; ++i) threads.emplace_back(task, i);
        task(0);
    } catch (...) {
        for (auto& thread : threads) thread.join();
        throw;
    }
    for (auto& thread : threads) thread.join();
}

void split_tree_nodes(const std::vector<Node>& left, const std::vector<Node>& right,
                      bool self, Pair pair, std::vector<Pair>& queue) {
    const auto& a = left[pair[0]];
    const auto& b = right[pair[1]];
    if (self && pair[0] == pair[1]) {
        queue.push_back({a.left, a.left});
        queue.push_back({a.left, a.right});
        queue.push_back({a.right, a.right});
    } else if (!a.is_leaf() && (b.is_leaf() || a.size() >= b.size())) {
        queue.push_back({a.left, pair[1]});
        queue.push_back({a.right, pair[1]});
    } else {
        queue.push_back({pair[0], b.left});
        queue.push_back({pair[0], b.right});
    }
}

void split(const std::vector<Node>& nodes, Pair pair, std::vector<Pair>& queue) {
    split_tree_nodes(nodes, nodes, true, pair, queue);
}

std::vector<Pair> seed_work(const std::vector<Node>& nodes, std::uint64_t& visits) {
    std::vector<Pair> tasks{{0, 0}};
    for (unsigned depth = 0; depth < 12 && tasks.size() < 2048; ++depth) {
        std::vector<Pair> next;
        bool branches = false;
        for (const auto pair : tasks) {
            const auto& a = nodes[pair[0]];
            const auto& b = nodes[pair[1]];
            if (a.is_leaf() && b.is_leaf()) next.push_back(pair);
            else {
                ++visits;
                if (!overlaps(a.box, b.box)) continue;
                split(nodes, pair, next);
                branches = true;
            }
        }
        tasks.swap(next);
        if (!branches) break;
    }
    return tasks;
}

#ifdef TOON_MESH_TREE_CONTROL
thread_local std::vector<Pair>* mesh_tree_observed_global_pairs = nullptr;
#endif

void traverse(const std::vector<Node>& nodes, const std::vector<MortonEntry>& order,
              const std::vector<Triangle>& triangles, Pair root, std::vector<Pair>& queue,
              Result& result, const Job& job) {
    queue.push_back(root);
    while (!queue.empty()) {
        if ((result.nodes & 1023) == 0 && job.cancelled.load(std::memory_order_relaxed)) break;
        ++result.nodes;
        const auto pair = queue.back();
        queue.pop_back();
        const auto& a = nodes[pair[0]];
        const auto& b = nodes[pair[1]];
        if (!overlaps(a.box, b.box)) continue;
        if (!a.is_leaf() || !b.is_leaf()) { split(nodes, pair, queue); continue; }

        const bool same = pair[0] == pair[1];
        for (auto i = a.begin; i < a.end; ++i) {
            for (auto j = same ? i + 1 : b.begin; j < b.end; ++j) {
                if (++result.leaf_tests > max_visits) throw std::length_error("intersection leaf budget");
                const auto x = order[i].row;
                const auto y = order[j].row;
                if (!overlaps(triangles[x].box, triangles[y].box)) continue;
                if (++result.candidates > max_candidates) throw std::length_error("intersection pair budget");
                const Pair key{std::min(x, y), std::max(x, y)};
#ifdef TOON_MESH_TREE_CONTROL
                if (mesh_tree_observed_global_pairs) mesh_tree_observed_global_pairs->push_back(key);
#endif
                intersect(triangles[key[0]], triangles[key[1]], key, result);
            }
        }
    }
    queue.clear();
}

template<class T>
void append(std::vector<T>& target, std::vector<T>& values) {
    target.insert(target.end(), std::make_move_iterator(values.begin()), std::make_move_iterator(values.end()));
}

bool prepare_triangle(Triangle& triangle) {
    for (const auto& vertex : triangle.vertices) {
        // Normal products and Morton spans must fit binary64.
        for (const auto value : vertex)
            if (!std::isfinite(value) || std::abs(value) > 1.e60) return false;
        expand(triangle.box, vertex);
    }
    triangle.normal = cross(minus(triangle.vertices[1], triangle.vertices[0]),
                            minus(triangle.vertices[2], triangle.vertices[0]));
    return true;
}

template<class Loader>
int compute(Job& job, Index count, unsigned threads, Loader&& load_triangle) {
    job.result = {};
    if (job.cancelled.load(std::memory_order_relaxed)) return 1;
    if (count == 0) return 0;
    const auto hardware = std::max(1u, std::thread::hardware_concurrency());
    threads = std::max(1u, std::min({threads, hardware, (count + 4095) / 4096}));
    std::vector<Triangle> triangles(count);
    std::vector<Box> bounds(threads);
    std::atomic<bool> invalid{false};
    run_threads(threads, [&](unsigned worker) {
        auto& local = bounds[worker];
        const auto begin = std::uint64_t(count) * worker / threads;
        const auto end = std::uint64_t(count) * (worker + 1) / threads;
        std::size_t mesh = 0;
        for (auto row = begin; row < end; ++row) {
            if ((row & 1023) == 0 && job.cancelled.load(std::memory_order_relaxed)) return;
            auto& triangle = triangles[row];
            if (!load_triangle(triangle.vertices, row, mesh)) {
                invalid.store(true, std::memory_order_relaxed);
                return;
            }
            if (!prepare_triangle(triangle)) {
                invalid.store(true, std::memory_order_relaxed);
                return;
            }
            join(local, triangle.box);
        }
    });
    if (invalid.load(std::memory_order_relaxed)) return -2;
    if (job.cancelled.load(std::memory_order_relaxed)) return 1;
    Box scene = bounds.front();
    for (const auto& box : bounds) join(scene, box);

    std::vector<MortonEntry> order(count);
    for (Index row = 0; row < count; ++row) order[row] = {morton_code(triangles[row].box, scene), row};
    radix_sort(order);
    std::vector<Node> nodes;
    nodes.reserve(count);
    build_node(nodes, triangles, order, 0, count);
    std::uint64_t initial_visits = 0;
    const auto tasks = seed_work(nodes, initial_visits);
    std::vector<Result> per_thread(threads);
    std::atomic<std::size_t> next{0};
    std::atomic<bool> failed{false};
    run_threads(threads, [&](unsigned worker) {
        try {
            std::vector<Pair> queue;
            auto& output = per_thread[worker];
            while (!failed.load(std::memory_order_relaxed) && !job.cancelled.load(std::memory_order_relaxed)) {
                const auto task = next.fetch_add(1, std::memory_order_relaxed);
                if (task >= tasks.size()) return;
                traverse(nodes, order, triangles, tasks[task], queue, output, job);
                if (output.nodes > max_visits) throw std::length_error("intersection node budget");
            }
        } catch (...) {
            failed.store(true, std::memory_order_relaxed);
        }
    });
    if (failed.load(std::memory_order_relaxed)) return -3;
    if (job.cancelled.load(std::memory_order_relaxed)) return 1;
    job.result.nodes = initial_visits;
    for (const auto& part : per_thread) {
        job.result.nodes += part.nodes;
        job.result.candidates += part.candidates;
        job.result.exact_worker_seconds += part.exact_worker_seconds;
        for (std::size_t i = 0; i < part.exact.size(); ++i) job.result.exact[i] += part.exact[i];
        job.result.leaf_tests += part.leaf_tests;
    }
    if (job.result.nodes > max_visits || job.result.leaf_tests > max_visits
            || job.result.candidates > max_candidates) return -3;
    for (auto& part : per_thread) {
        append(job.result.pairs, part.pairs);
        append(job.result.segments, part.segments);
        append(job.result.masks, part.masks);
        append(job.result.ambiguous, part.ambiguous);
        append(job.result.ambiguous_axis, part.ambiguous_axis);
    }
    return 0;
}

using Feature = std::array<std::int64_t, 3>;

Feature feature(const std::int64_t* vertices, std::uint8_t mask) {
    Feature key{-1, -1, -1};
    unsigned count = 0;
    for (unsigned bit = 0; bit < 3; ++bit) {
        if (mask & (1u << bit)) key[count++] = vertices[bit];
    }
    std::sort(key.begin(), key.begin() + count);
    return key;
}

template<class PairAt, class MaskAt>
std::int64_t number_endpoints(std::uint64_t count, std::uint64_t triangles, const std::int64_t* vertices,
                              std::int64_t* output, PairAt&& pair_at, MaskAt&& mask_at) {
    if (!count) return 0;
    struct Endpoint { std::array<Feature, 2> key; std::uint64_t row; };
    std::vector<Endpoint> endpoints;
    endpoints.reserve(count*2);
    for (std::uint64_t row = 0; row < count; ++row) {
        const auto [a, b] = pair_at(row);
        if (a >= triangles || b >= triangles) return -1;
        for (unsigned end = 0; end < 2; ++end) {
            const auto m = mask_at(row, end*2);
            const auto n = mask_at(row, end*2+1);
            if (m > 7 || n > 7) return -1;
            auto first = feature(vertices+a*3, m);
            auto second = feature(vertices+b*3, n);
            if (second < first) std::swap(first, second);
            endpoints.push_back({{first, second}, row*2+end});
        }
    }
    std::sort(endpoints.begin(), endpoints.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
    std::int64_t identity = 0;
    output[endpoints.front().row] = identity;
    for (std::size_t i = 1; i < endpoints.size(); ++i) {
        identity += endpoints[i-1].key != endpoints[i].key;
        output[endpoints[i].row] = identity;
    }
    return identity + 1;
}

bool finish_topology(Job& job, std::uint64_t triangles, const std::int64_t* vertices) {
    auto& result = job.result;
    // A caller that uses a conservative fallback must merge its extra
    // segments before applying the same deterministic integer topology.
    if (!result.ambiguous.empty()) return true;
    const auto begin = WorldClock::now();
    if (!std::is_sorted(result.pairs.begin(), result.pairs.end())) {
        struct Record {
            Pair pair;
            std::array<Vec, 2> segment;
            Masks masks;
        };
        std::vector<Record> records;
        records.reserve(result.pairs.size());
        for (std::size_t row = 0; row < result.pairs.size(); ++row) {
            records.push_back({result.pairs[row], result.segments[row], result.masks[row]});
        }
        std::sort(records.begin(), records.end(), [](const auto& a, const auto& b) { return a.pair < b.pair; });
        for (std::size_t row = 0; row < records.size(); ++row) {
            result.pairs[row] = records[row].pair;
            result.segments[row] = records[row].segment;
            result.masks[row] = records[row].masks;
        }
    }
    result.endpoints.resize(result.pairs.size()*2);
    const auto count = number_endpoints(result.pairs.size(), triangles, vertices, result.endpoints.data(),
        [&](auto row) { return result.pairs[row]; },
        [&](auto row, auto column) { return result.masks[row][column]; });
    if (count < 0) return false;
    if (job.cancelled.load(std::memory_order_relaxed)) return true;
    result.endpoint_count = static_cast<std::uint64_t>(count);
    result.topology_seconds = std::chrono::duration<double>(WorldClock::now()-begin).count();
    result.topology_ready = 1;
    return true;
}

struct ObjectProjection {
    const double* vertices;
    const std::int64_t* triangles;
    const std::int64_t* face_starts;
    const std::int64_t* loops;
    const double* normals;
    double* clips;
    double* projected;
    double* triangle_facing;
    double* face_facing;
    std::uint8_t* valid;
    std::uint64_t vertex_count;
    std::uint64_t triangle_count;
    std::uint64_t face_count;
    std::uint64_t loop_count;
};

struct WorldInput {
    const void* vertices;
    const void* triangles;
    std::uint64_t vertex_count;
    std::uint64_t triangle_count;
    std::int64_t face_offset;
    std::uint32_t value_bytes;
    std::uint32_t index_bytes;
};

struct WorldColumns {
    double* triangles;
    std::int64_t* vertices;
    std::int64_t* references;
    std::int64_t* tags;
};

Vec read_vertex(const WorldInput& mesh, std::uint64_t index) {
    if (mesh.value_bytes == 4) {
        const auto* point = static_cast<const float*>(mesh.vertices) + index*3;
        return {point[0], point[1], point[2]};
    }
    const auto* point = static_cast<const double*>(mesh.vertices) + index*3;
    return {point[0], point[1], point[2]};
}

Vec load(const double* values) { return {values[0], values[1], values[2]}; }

Vec divide(const Vec& value, double scalar) {
    return {value[0]/scalar, value[1]/scalar, value[2]/scalar};
}

double facing(const Vec& normal, const Vec& direction, double length) {
    const double distance = std::sqrt(dot(direction, direction));
    return (length > 0.0 && distance > 0.0) ? dot(divide(normal, length), divide(direction, distance)) : 0.0;
}

bool project_row(const ObjectProjection& mesh, const double* mvp, double near_weight, std::uint64_t row) {
    const auto point = load(mesh.vertices + row*3);
    auto* clip = mesh.clips + row*4;
    auto* xyw = mesh.projected + row*3;
    for (unsigned axis = 0; axis < 4; ++axis) {
        const auto* matrix_row = mvp + axis*4;
        clip[axis] = dot(point, load(matrix_row)) + matrix_row[3];
        if (!std::isfinite(clip[axis])) return false;
    }
    const auto w = clip[3];
    xyw[0] = w > 0.0 ? clip[0]/w : 0.0;
    xyw[1] = w > 0.0 ? clip[1]/w : 0.0;
    xyw[2] = w > 0.0 ? near_weight/w - 2.0 : -2.0;
    return std::abs(xyw[0]) <= 1.e75 && std::abs(xyw[1]) <= 1.e75 && std::abs(xyw[2]) <= 1.e75;
}

bool triangle_row(const ObjectProjection& mesh, const Vec& camera, std::uint64_t row) {
    std::array<Vec, 3> points;
    for (unsigned corner = 0; corner < 3; ++corner) {
        const auto index = static_cast<std::uint64_t>(mesh.triangles[row*3+corner]);
        if (index >= mesh.vertex_count) return false;
        points[corner] = load(mesh.vertices + index*3);
    }
    const auto normal = cross(minus(points[1], points[0]), minus(points[2], points[0]));
    const auto length = std::sqrt(dot(normal, normal));
    if (!std::isfinite(length)) return false;
    Vec center;
    for (unsigned axis = 0; axis < 3; ++axis) {
        center[axis] = ((points[0][axis] + points[1][axis]) + points[2][axis]) / 3.0;
    }
    mesh.valid[row] = static_cast<std::uint8_t>(length > 0.0);
    auto* output = mesh.triangle_facing + row*3;
    output[0] = output[1] = 0.0;
    output[2] = facing(normal, minus(camera, center), length);
    return std::isfinite(output[2]);
}

bool face_row(const ObjectProjection& mesh, const Vec& camera, std::uint64_t row) {
    const auto first = static_cast<std::uint64_t>(mesh.face_starts[row]);
    const auto last = row+1 == mesh.face_count ? mesh.loop_count : static_cast<std::uint64_t>(mesh.face_starts[row+1]);
    if (first > last || last > mesh.loop_count || last - first < 3) return false;
    Vec center{};
    for (auto corner = first; corner < last; ++corner) {
        const auto index = static_cast<std::uint64_t>(mesh.loops[corner]);
        if (index >= mesh.vertex_count) return false;
        const auto point = load(mesh.vertices + index*3);
        for (unsigned axis = 0; axis < 3; ++axis) center[axis] += point[axis];
    }
    center = divide(center, static_cast<double>(last - first));
    const auto normal = load(mesh.normals + row*3);
    auto* output = mesh.face_facing + row*3;
    output[0] = output[1] = 0.0;
    output[2] = facing(normal, minus(camera, center), std::sqrt(dot(normal, normal)));
    return std::isfinite(output[2]);
}
}

extern "C" __declspec(dllexport) std::uint32_t toon_geometry_abi() noexcept { return 1; }

extern "C" __declspec(dllexport) void* toon_intersection_create() noexcept {
    try { return new Job; } catch (...) { return nullptr; }
}

extern "C" __declspec(dllexport) void toon_intersection_cancel(void* handle) noexcept {
    if (handle) static_cast<Job*>(handle)->cancelled.store(true, std::memory_order_relaxed);
}

extern "C" __declspec(dllexport) void toon_intersection_close(void* handle) noexcept {
    delete static_cast<Job*>(handle);
}

extern "C" __declspec(dllexport) int toon_intersection_compute(
        void* handle, const double* input, std::uint64_t count, unsigned threads) noexcept {
    if (!handle || (count && !input) || count > max_triangles || !threads) return -2;
    try {
        return compute(*static_cast<Job*>(handle), static_cast<Index>(count), threads,
                       [input](auto& vertices, auto row, auto&) {
            std::memcpy(vertices.data(), input + row*9, sizeof(vertices));
            return true;
        });
    }
    catch (...) { return -3; }
}

extern "C" __declspec(dllexport) int toon_intersection_meshes(
        void* handle, const WorldInput* meshes, std::uint64_t mesh_count, WorldColumns* columns,
        std::uint64_t count, unsigned threads) noexcept {
    if (!handle || !meshes || !columns || count > max_triangles || !threads) return -2;
    if (count && (!columns->triangles || !columns->vertices || !columns->references || !columns->tags)) return -2;
    try {
        struct Offset { std::uint64_t triangles, vertices; };
        std::vector<Offset> offsets{{0, 0}};
        for (std::uint64_t i = 0; i < mesh_count; ++i) {
            const auto& mesh = meshes[i];
            const auto& offset = offsets.back();
            if ((mesh.triangle_count && (!mesh.triangles || !mesh.vertices))
                    || (mesh.value_bytes != 4 && mesh.value_bytes != 8)
                    || (mesh.index_bytes != 4 && mesh.index_bytes != 8)
                    || mesh.triangle_count > count - offset.triangles
                    || mesh.vertex_count > std::uint64_t(INT64_MAX) - offset.vertices
                    || mesh.face_offset < 0 || mesh.triangle_count > std::uint64_t(INT64_MAX-mesh.face_offset)) return -2;
            offsets.push_back({offset.triangles + mesh.triangle_count, offset.vertices + mesh.vertex_count});
        }
        if (count != offsets.back().triangles) return -2;
        auto& job = *static_cast<Job*>(handle);
        const auto status = compute(job, static_cast<Index>(count), threads,
                       [&](auto& vertices, auto row, std::size_t& mesh_id) {
            while (row >= offsets[mesh_id+1].triangles) ++mesh_id;
            const auto& mesh = meshes[mesh_id];
            const auto local = row - offsets[mesh_id].triangles;
            for (unsigned corner = 0; corner < 3; ++corner) {
                const auto ordinal = local*3+corner;
                const auto index = static_cast<std::uint64_t>(mesh.index_bytes == 4
                    ? static_cast<const std::int32_t*>(mesh.triangles)[ordinal]
                    : static_cast<const std::int64_t*>(mesh.triangles)[ordinal]);
                if (index >= mesh.vertex_count) return false;
                vertices[corner] = read_vertex(mesh, index);
                columns->vertices[row*3+corner] = static_cast<std::int64_t>(offsets[mesh_id].vertices + index);
            }
            std::memcpy(columns->triangles + row*9, vertices.data(), sizeof(vertices));
            columns->references[row*2] = static_cast<std::int64_t>(mesh_id);
            columns->references[row*2+1] = static_cast<std::int64_t>(local);
            columns->tags[row] = mesh.face_offset + static_cast<std::int64_t>(local);
            return true;
        });
        if (status) return status;
        if (!finish_topology(job, count, columns->vertices)) return -3;
        return job.cancelled.load(std::memory_order_relaxed) ? 1 : 0;
    } catch (...) { return -3; }
}

extern "C" __declspec(dllexport) void toon_intersection_result(void* handle, ResultView* output) noexcept {
    if (!handle || !output) return;
    const auto& result = static_cast<Job*>(handle)->result;
    *output = {result.pairs.data(), result.segments.data(), result.masks.data(),
        result.ambiguous.data(), result.ambiguous_axis.data(), result.pairs.size(),
        result.ambiguous.size(), result.nodes, result.leaf_tests, result.candidates};
}

extern "C" __declspec(dllexport) int toon_intersection_completed_world(void* handle, CompletedWorld* output) noexcept {
    if (!handle || !output) return -1;
    const auto& result = static_cast<Job*>(handle)->result;
    *output = {result.topology_ready ? result.endpoints.data() : nullptr, result.endpoint_count,
               result.topology_ready, result.topology_seconds, result.exact_worker_seconds, result.exact};
    return 0;
}

extern "C" __declspec(dllexport) int toon_object_projection(
        const ObjectProjection* meshes, std::uint64_t mesh_count, const double* mvp,
        const double* camera_origin, double near_weight, unsigned threads) noexcept {
    if (!meshes || !mvp || !camera_origin || !threads || !(near_weight > 0.0)) return -1;
    try {
        struct Work { std::uint64_t mesh; std::uint64_t first; std::uint64_t last; unsigned stage; };
        constexpr std::uint64_t granularity = 4096;
        std::vector<Work> tasks;
        for (std::uint64_t i = 0; i < mesh_count; ++i) {
            const auto& mesh = meshes[i];
            const std::array<std::uint64_t, 3> counts{mesh.vertex_count, mesh.triangle_count, mesh.face_count};
            for (unsigned stage = 0; stage < counts.size(); ++stage) {
                for (std::uint64_t begin = 0; begin < counts[stage]; begin += granularity) {
                    tasks.push_back({i, begin, std::min(begin+granularity, counts[stage]), stage});
                }
            }
        }
        if (tasks.empty()) return 0;
        const auto hardware = std::max(1u, std::thread::hardware_concurrency());
        threads = std::min({threads, hardware, static_cast<unsigned>(tasks.size())});
        const auto camera = load(camera_origin);
        std::atomic<std::size_t> next{0};
        std::atomic<bool> declined{false};
        run_threads(threads, [&](unsigned) {
            while (!declined.load(std::memory_order_relaxed)) {
                const auto index = next.fetch_add(1, std::memory_order_relaxed);
                if (index >= tasks.size()) return;
                const auto& task = tasks[index];
                const auto& mesh = meshes[task.mesh];
                for (auto row = task.first; row < task.last; ++row) {
                    bool valid;
                    if (task.stage == 0) valid = project_row(mesh, mvp, near_weight, row);
                    else if (task.stage == 1) valid = triangle_row(mesh, camera, row);
                    else valid = face_row(mesh, camera, row);
                    if (!valid) {
                        declined.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        });
        return declined.load(std::memory_order_relaxed) ? 1 : 0;
    } catch (...) { return -2; }
}

extern "C" __declspec(dllexport) std::int64_t toon_intersection_topology(
        std::uint64_t count, std::uint64_t triangles, const std::int64_t* vertices,
        const std::int64_t* pairs, const std::uint8_t* masks, std::int64_t* output) noexcept {
    if (!count) return 0;
    if (!vertices || !pairs || !masks || !output || count > max_candidates || triangles > max_triangles) return -1;
    try {
        const auto read_pair = [pairs](auto row) {
            return std::array<std::uint64_t, 2>{static_cast<std::uint64_t>(pairs[row*2]),
                                               static_cast<std::uint64_t>(pairs[row*2+1])};
        };
        return number_endpoints(count, triangles, vertices, output, read_pair,
                                [masks](auto row, auto column) { return masks[row*4+column]; });
    } catch (...) { return -1; }
}

#include "../mesh_pipeline_tree/mesh_pipeline_tree.inl"

#include "mesh_scene.inl"
#include "mesh_scene_exports.inl"

#pragma float_control(pop)

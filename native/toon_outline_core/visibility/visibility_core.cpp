// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <memory>
#include <new>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using Index = std::uint32_t;
using Vec = std::array<float, 3>;
constexpr Index kTextureIndexLimit = 1U << 24;
constexpr Index kGrain = 4096;
constexpr std::size_t kLayoutBudget = 16U * 1024U * 1024U;

struct MeshInput {
    const float* vertices;
    const std::int32_t* triangles;
    Index vertex_count;
    Index triangle_count;
    Index face_offset;
};

struct Statistics {
    double gather_seconds;
    double tree_seconds;
    double cost_ratio;
    std::uint64_t retained_bytes;
    Index node_count;
    Index thread_count;
    Index mode; // 0: median, 1: refit, 2: median after refit quality guard
};

struct Triangle {
    float v[3][4];
};

struct Node {
    float lo[4];
    float hi[4];
};

static_assert(sizeof(Triangle) == 12 * sizeof(float));
static_assert(sizeof(Node) == 8 * sizeof(float));

struct Range {
    Index node;
    Index begin;
    Index count;
};

struct Chunk {
    Index mesh;
    Index local;
    Index offset;
    Index count;
};

Index node_count(Index count, Index leaf_size) {
    if (!count) return 0;
    Index groups = 1;
    while (count / groups > leaf_size) groups *= 2;
    const Index extra = count / groups == leaf_size ? count % groups : 0;
    return 2 * (groups + extra) - 1;
}

double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

class Workers {
public:
    explicit Workers(Index requested) {
        const auto available = std::max(1U, std::thread::hardware_concurrency());
        const auto total = std::clamp(requested ? requested : 12U, 1U, available);
        workers_.reserve(total - 1);
        for (Index i = 1; i < total; ++i) {
            try {
                workers_.emplace_back([this] { worker(); });
            } catch (...) {
                // Keep the workers already started when Windows is under resource pressure.
                break;
            }
        }
    }

    ~Workers() {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        work_ready_.notify_all();
        for (auto& worker : workers_) worker.join();
    }

    Index count() const { return static_cast<Index>(workers_.size() + 1); }

    template<class F>
    void run(Index size, const F& work) {
        if (size <= 1 || workers_.empty()) {
            for (Index i = 0; i < size; ++i) work(i);
            return;
        }
        {
            std::lock_guard lock(mutex_);
            operation_ = work;
            size_ = size;
            next_.store(0, std::memory_order_relaxed);
            pending_ = workers_.size();
            ++epoch_;
        }
        work_ready_.notify_all();
        drain();
        std::unique_lock lock(mutex_);
        work_done_.wait(lock, [this] { return pending_ == 0; });
        operation_ = {};
    }

private:
    void drain() {
        for (Index i = next_.fetch_add(1, std::memory_order_relaxed); i < size_;
             i = next_.fetch_add(1, std::memory_order_relaxed)) {
            operation_(i);
        }
    }

    void worker() {
        std::uint64_t epoch = 0;
        std::unique_lock lock(mutex_);
        while (true) {
            work_ready_.wait(lock, [this, epoch] { return stopping_ || epoch_ != epoch; });
            if (stopping_) return;
            epoch = epoch_;
            lock.unlock();
            drain();
            lock.lock();
            if (--pending_ == 0) work_done_.notify_one();
        }
    }

    std::mutex mutex_;
    std::condition_variable work_ready_, work_done_;
    std::vector<std::thread> workers_;
    std::atomic<Index> next_{0};
    std::function<void(Index)> operation_;
    Index size_ = 0;
    std::size_t pending_ = 0;
    std::uint64_t epoch_ = 0;
    bool stopping_ = false;
};

struct MeshTopology {
    Index vertices;
    Index triangles;
    Index offset;
};

struct Layout {
    Index leaf_size = 0;
    std::vector<Range> frontier;
    std::vector<Range> parents;
    std::vector<Index> scatter;
    std::vector<MeshTopology> meshes;
    std::vector<std::int32_t> connections;
    double cost = 0.;

    std::size_t bytes() const {
        return frontier.capacity() * sizeof(Range) + parents.capacity() * sizeof(Range)
             + scatter.capacity() * sizeof(Index) + meshes.capacity() * sizeof(MeshTopology)
             + connections.capacity() * sizeof(std::int32_t);
    }

    bool matches(const MeshInput* input, Index mesh_count, Index leaf) const {
        if (leaf != leaf_size || mesh_count != meshes.size()) return false;
        std::size_t offset = 0;
        for (Index i = 0; i < mesh_count; ++i) {
            const auto& last = meshes[i];
            const auto& mesh = input[i];
            if (mesh.vertex_count != last.vertices || mesh.triangle_count != last.triangles ||
                mesh.face_offset != last.offset) return false;
            const std::size_t entries = std::size_t(mesh.triangle_count) * 3;
            if (entries && std::memcmp(connections.data() + offset, mesh.triangles,
                                       entries * sizeof(std::int32_t)) != 0) return false;
            offset += entries;
        }
        return true;
    }
};

void leaf_bounds(Node& node, const Triangle* triangles, const Range& range) {
    for (Index axis = 0; axis < 3; ++axis) {
        float low = triangles[range.begin].v[0][axis];
        float high = low;
        for (Index i = range.begin; i < range.begin + range.count; ++i) {
            const auto& triangle = triangles[i];
            low = std::min(low, std::min({triangle.v[0][axis], triangle.v[1][axis], triangle.v[2][axis]}));
            high = std::max(high, std::max({triangle.v[0][axis], triangle.v[1][axis], triangle.v[2][axis]}));
        }
        node.lo[axis] = low;
        node.hi[axis] = high;
    }
    node.lo[3] = static_cast<float>(range.begin);
    node.hi[3] = -static_cast<float>(range.count);
}

void parent_bounds(Node* nodes, Index parent, Index left, Index right) {
    auto& node = nodes[parent];
    for (Index axis = 0; axis < 3; ++axis) {
        node.lo[axis] = std::min(nodes[left].lo[axis], nodes[right].lo[axis]);
        node.hi[axis] = std::max(nodes[left].hi[axis], nodes[right].hi[axis]);
    }
    node.lo[3] = static_cast<float>(left);
    node.hi[3] = static_cast<float>(right);
}

std::pair<Range, Range> children(Index leaf_size, Range root) {
    const Index half = root.count / 2;
    const Index left = root.node + 1;
    return {{left, root.begin, half},
            {left + node_count(half, leaf_size), root.begin + half, root.count - half}};
}

void refit_branch(Node* nodes, const Triangle* triangles, Index leaf_size, Range root) {
    if (root.count <= leaf_size) {
        leaf_bounds(nodes[root.node], triangles, root);
        return;
    }
    const auto [left, right] = children(leaf_size, root);
    refit_branch(nodes, triangles, leaf_size, left);
    refit_branch(nodes, triangles, leaf_size, right);
    parent_bounds(nodes, root.node, left.node, right.node);
}

void partition(Index* order, const Vec* centers, Range range) {
    Index* first = order + range.begin;
    Index* last = first + range.count;
    Vec low = centers[*first];
    Vec high = low;
    for (auto item = first + 1; item != last; ++item) {
        const auto& center = centers[*item];
        for (Index axis = 0; axis < 3; ++axis) {
            low[axis] = std::min(low[axis], center[axis]);
            high[axis] = std::max(high[axis], center[axis]);
        }
    }
    Index axis = 0;
    for (Index candidate = 1; candidate < 3; ++candidate) {
        if (high[candidate] - low[candidate] > high[axis] - low[axis]) axis = candidate;
    }
    std::nth_element(first, first + range.count / 2, last, [centers, axis](Index l, Index r) {
        const float a = centers[l][axis];
        const float b = centers[r][axis];
        return a < b || (a == b && l < r);
    });
}

void build_branch(Index* order, const Vec* centers, Index leaf_size, Range root,
                  const std::atomic<bool>& cancelled) {
    if (root.count <= leaf_size || cancelled.load(std::memory_order_relaxed)) return;
    partition(order, centers, root);
    const auto [left, right] = children(leaf_size, root);
    build_branch(order, centers, leaf_size, left, cancelled);
    build_branch(order, centers, leaf_size, right, cancelled);
}

double surface_area(const Node& node) {
    const double x = double(node.hi[0]) - node.lo[0];
    const double y = double(node.hi[1]) - node.lo[1];
    const double z = double(node.hi[2]) - node.lo[2];
    return x * y + y * z + z * x;
}

double tree_cost(const Node* nodes, Index count) {
    const double root = surface_area(nodes[0]);
    if (!(root > 0 && std::isfinite(root))) return std::numeric_limits<double>::infinity();
    double cost = 0;
    for (Index index = 0; index < count; ++index) {
        const auto& node = nodes[index];
        const double primitive_cost = node.hi[3] < 0.f ? -node.hi[3] - 1. : 0.;
        cost += surface_area(node) * (1. + primitive_cost);
    }
    return cost / root;
}

class State {
public:
    explicit State(Index workers) : workers_(workers) {}

    void clear() {
        std::lock_guard lock(activity_);
        clear_layout();
    }
    void cancel() { cancelled_.store(true, std::memory_order_relaxed); }

    int build(const MeshInput* input, Index mesh_count, Index leaf_size, Node* nodes,
              Index node_rows, Triangle* triangles, Index triangle_rows, Statistics& result) {
        std::unique_lock activity(activity_, std::try_to_lock);
        if (!activity.owns_lock()) return -4;
        cancelled_.store(false, std::memory_order_relaxed);
        result = {};
        result.thread_count = workers_.count();
        if (leaf_size < 1 || leaf_size > 256 || (mesh_count && !input)) return -1;
        std::vector<Chunk> chunks;
        std::uint64_t total = 0;
        for (Index i = 0; i < mesh_count; ++i) {
            const auto& mesh = input[i];
            if (!mesh.triangle_count) continue;
            if (!mesh.vertices || !mesh.triangles || !mesh.vertex_count ||
                std::uint64_t(mesh.face_offset) + mesh.triangle_count > kTextureIndexLimit)
                return -1;
            if (total + mesh.triangle_count >= kTextureIndexLimit) return -1;
            for (Index local = 0; local < mesh.triangle_count; local += kGrain) {
                chunks.push_back({i, local, static_cast<Index>(total) + local,
                                  std::min(kGrain, mesh.triangle_count - local)});
            }
            total += mesh.triangle_count;
        }
        const auto count = static_cast<Index>(total);
        const auto node_total = node_count(count, leaf_size);
        if (node_total >= kTextureIndexLimit || node_rows != 2 * node_total ||
            triangle_rows != 3 * count || (count && (!nodes || !triangles))) return -1;
        result.node_count = node_total;
        if (!count) {
            clear_layout();
            return 0;
        }

        const bool refit = count >= 4096 && layout_.matches(input, mesh_count, leaf_size);
        if (refit) {
            const auto gather_begin = Clock::now();
            if (!gather(input, chunks, triangles, layout_.scatter.data(), nullptr)) return error();
            result.gather_seconds = seconds(gather_begin);
            const auto tree_begin = Clock::now();
            bounds(nodes, triangles, layout_);
            if (cancelled_.load(std::memory_order_relaxed)) return -2;
            const auto cost = tree_cost(nodes, node_total);
            result.tree_seconds = seconds(tree_begin);
            result.cost_ratio = cost / layout_.cost;
            if (cancelled_.load(std::memory_order_relaxed)) return -2;
            if (std::isfinite(cost) && result.cost_ratio <= 1.35) {
                result.mode = 1;
                result.retained_bytes = layout_.bytes();
                return 0;
            }
            result.mode = 2;
        }

        // Overwrite the candidate output only. Keep the prior refit layout until
        // all gathers, partitions and bounds for the replacement succeed.
        const auto gather_begin = Clock::now();
        std::unique_ptr<Triangle[]> original(new Triangle[count]);
        std::unique_ptr<Vec[]> centers(new Vec[count]);
        if (!gather(input, chunks, original.get(), nullptr, centers.get())) return error();
        result.gather_seconds += seconds(gather_begin);

        const auto tree_begin = Clock::now();
        Layout next;
        next.leaf_size = leaf_size;
        next.frontier.push_back({0, 0, count});
        std::vector<Index> order(count);
        std::iota(order.begin(), order.end(), Index(0));
        while (next.frontier.size() < std::size_t(workers_.count()) * 4 &&
               next.frontier.front().count >= 2 * std::max(64U, leaf_size)) {
            const auto frontier_count = static_cast<Index>(next.frontier.size());
            workers_.run(frontier_count, [&](Index i) {
                if (!cancelled_.load(std::memory_order_relaxed))
                    partition(order.data(), centers.get(), next.frontier[i]);
            });
            if (cancelled_.load(std::memory_order_relaxed)) return -2;
            std::vector<Range> split;
            split.reserve(frontier_count * 2);
            for (const auto& range : next.frontier) {
                const auto [left, right] = children(leaf_size, range);
                next.parents.push_back(range);
                split.push_back(left);
                split.push_back(right);
            }
            next.frontier = std::move(split);
        }
        workers_.run(static_cast<Index>(next.frontier.size()), [&](Index i) {
            build_branch(order.data(), centers.get(), leaf_size, next.frontier[i], cancelled_);
        });
        if (cancelled_.load(std::memory_order_relaxed)) return -2;

        const std::size_t topology_bytes = std::size_t(count) * (sizeof(Index) + 3 * sizeof(std::int32_t))
                                         + std::size_t(mesh_count) * sizeof(MeshTopology);
        if (count >= 4096 && topology_bytes < kLayoutBudget) next.scatter.resize(count);
        workers_.run((count + kGrain - 1) / kGrain, [&](Index group) {
            if (cancelled_.load(std::memory_order_relaxed)) return;
            const Index start = group * kGrain;
            const Index end = std::min(count, start + kGrain);
            for (Index i = start; i < end; ++i) {
                triangles[i] = original[order[i]];
                if (!next.scatter.empty()) next.scatter[order[i]] = i;
            }
        });
        if (cancelled_.load(std::memory_order_relaxed)) return -2;
        bounds(nodes, triangles, next);
        if (cancelled_.load(std::memory_order_relaxed)) return -2;
        next.cost = tree_cost(nodes, node_total);
        if (!next.scatter.empty() && std::isfinite(next.cost)) {
            next.meshes.reserve(mesh_count);
            next.connections.reserve(std::size_t(count) * 3);
            for (Index i = 0; i < mesh_count; ++i) {
                const auto& mesh = input[i];
                next.meshes.push_back({mesh.vertex_count, mesh.triangle_count, mesh.face_offset});
                if (mesh.triangle_count)
                    next.connections.insert(next.connections.end(), mesh.triangles,
                                            mesh.triangles + std::size_t(mesh.triangle_count) * 3);
            }
        }
        if (cancelled_.load(std::memory_order_relaxed)) return -2;
        if (next.connections.empty() || next.bytes() > kLayoutBudget) clear_layout();
        else layout_ = std::move(next);
        result.retained_bytes = layout_.bytes();
        result.tree_seconds += seconds(tree_begin);
        return 0;
    }

private:
    void clear_layout() { layout_ = {}; }

    int error() const { return cancelled_.load(std::memory_order_relaxed) ? -2 : -1; }

    bool gather(const MeshInput* input, const std::vector<Chunk>& chunks, Triangle* target,
                const Index* scatter, Vec* centers) {
        std::atomic<bool> invalid{false};
        workers_.run(static_cast<Index>(chunks.size()), [&](Index chunk_index) {
            if (cancelled_.load(std::memory_order_relaxed)) return;
            const auto& chunk = chunks[chunk_index];
            const auto& mesh = input[chunk.mesh];
            for (Index i = 0; i < chunk.count; ++i) {
                const Index local = chunk.local + i;
                const Index global = chunk.offset + i;
                auto& triangle = target[scatter ? scatter[global] : global];
                for (Index corner = 0; corner < 3; ++corner) {
                    const auto row = std::size_t(local) * 3;
                    const auto index = mesh.triangles[row + corner];
                    if (index < 0 || static_cast<Index>(index) >= mesh.vertex_count) {
                        invalid.store(true, std::memory_order_relaxed);
                        return;
                    }
                    const auto* vertex = mesh.vertices + std::size_t(index) * 3;
                    for (Index axis = 0; axis < 3; ++axis) {
                        if (!std::isfinite(vertex[axis])) {
                            invalid.store(true, std::memory_order_relaxed);
                            return;
                        }
                        triangle.v[corner][axis] = vertex[axis];
                    }
                    triangle.v[corner][3] = corner ? 1.f : static_cast<float>(local + mesh.face_offset);
                }
                if (centers) {
                    for (Index axis = 0; axis < 3; ++axis) {
                        const float a = triangle.v[0][axis];
                        const float b = triangle.v[1][axis];
                        const float c = triangle.v[2][axis];
                        centers[global][axis] = std::min({a, b, c}) * .5f + std::max({a, b, c}) * .5f;
                    }
                }
            }
        });
        return !invalid.load(std::memory_order_relaxed) && !cancelled_.load(std::memory_order_relaxed);
    }

    void bounds(Node* nodes, const Triangle* triangles, const Layout& plan) {
        workers_.run(static_cast<Index>(plan.frontier.size()), [&](Index i) {
            if (!cancelled_.load(std::memory_order_relaxed))
                refit_branch(nodes, triangles, plan.leaf_size, plan.frontier[i]);
        });
        if (cancelled_.load(std::memory_order_relaxed)) return;
        for (auto it = plan.parents.rbegin(); it != plan.parents.rend(); ++it) {
            const auto [left, right] = children(plan.leaf_size, *it);
            parent_bounds(nodes, it->node, left.node, right.node);
        }
    }

    Workers workers_;
    Layout layout_;
    std::mutex activity_;
    std::atomic<bool> cancelled_{false};
};

} // namespace

#if defined(_WIN32)
#  define TOON_EXPORT extern "C" __declspec(dllexport)
#else
#  define TOON_EXPORT extern "C" __attribute__((visibility("default")))
#endif

TOON_EXPORT void* toon_outline_visibility_create(std::uint32_t workers) noexcept {
    try {
        return new State(workers);
    } catch (...) {
        return nullptr;
    }
}

TOON_EXPORT void toon_outline_visibility_destroy(void* state) noexcept {
    delete static_cast<State*>(state);
}

TOON_EXPORT void toon_outline_visibility_clear(void* state) noexcept {
    if (state) static_cast<State*>(state)->clear();
}

TOON_EXPORT void toon_outline_visibility_cancel(void* state) noexcept {
    if (state) static_cast<State*>(state)->cancel();
}

TOON_EXPORT std::uint32_t toon_outline_visibility_node_rows(std::uint32_t triangles,
                                                           std::uint32_t leaf_size) noexcept {
    if (triangles >= kTextureIndexLimit || leaf_size < 1 || leaf_size > 256) return 0;
    const auto count = node_count(triangles, leaf_size);
    return count < kTextureIndexLimit ? 2 * count : 0;
}

TOON_EXPORT int toon_outline_visibility_build(void* state, const MeshInput* meshes,
    std::uint32_t mesh_count, std::uint32_t leaf_size, float* nodes, std::uint32_t node_rows,
    float* triangles, std::uint32_t triangle_rows, Statistics* stats) noexcept {
    if (!state || !stats) return -1;
    try {
        return static_cast<State*>(state)->build(meshes, mesh_count, leaf_size,
            reinterpret_cast<Node*>(nodes), node_rows, reinterpret_cast<Triangle*>(triangles),
            triangle_rows, *stats);
    } catch (const std::bad_alloc&) {
        return -3;
    } catch (...) {
        return -5;
    }
}

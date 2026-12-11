// SPDX-License-Identifier: GPL-3.0-or-later
// Include inside the World translation unit, after its shared LBVH primitives.
namespace {
namespace mesh_pipeline {
struct MeshTree {
    std::vector<Triangle> triangles;
    std::vector<MortonEntry> order;
    std::vector<Node> nodes;
};

struct TraversalStats {
    std::uint64_t nodes = 0, leaf_tests = 0, candidates = 0;
};

inline bool cancelled(const std::atomic<bool>& token) noexcept {
    return token.load(std::memory_order_relaxed);
}

template<class Loader>
int build_tree(MeshTree& output, Index count, const std::atomic<bool>& token, Loader&& load) {
    if (count > max_triangles) return -2;
    if (cancelled(token)) return 1;
    try {
        MeshTree ready;
        if (count) {
            ready.triangles.resize(count);
            ready.order.resize(count);
            ready.nodes.reserve(count);
            Box scene;
            for (Index row = 0; row < count; ++row) {
                if ((row & 1023) == 0 && cancelled(token)) return 1;
                auto& triangle = ready.triangles[row];
                if (!load(triangle.vertices, row) || !prepare_triangle(triangle)) return -2;
                join(scene, triangle.box);
            }
            for (Index row = 0; row < count; ++row) {
                if ((row & 1023) == 0 && cancelled(token)) return 1;
                ready.order[row] = {morton_code(ready.triangles[row].box, scene), row};
            }
            radix_sort(ready.order, &token);
            build_node(ready.nodes, ready.triangles, ready.order, 0, count, &token);
        }
        if (cancelled(token)) return 1;
        output = std::move(ready);
        return 0;
    } catch (const TreeBuildCancelled&) {
        return 1;
    } catch (...) {
        return -3;
    }
}

struct TreePair {
    const MeshTree* left;
    const MeshTree* right;
    Index left_offset;
    Index right_offset;

    bool self() const noexcept { return left == right; }
    bool empty() const noexcept { return left->triangles.empty() || right->triangles.empty(); }

    bool valid() const noexcept {
        const auto left_end = std::uint64_t(left_offset) + left->triangles.size();
        const auto right_end = std::uint64_t(right_offset) + right->triangles.size();
        if (left_end > max_triangles || right_end > max_triangles) return false;
        if (self()) return left_offset == right_offset;
        return empty() || left_end <= right_offset;
    }
};

inline TreePair order_pair(const MeshTree& a, Index a_offset, const MeshTree& b, Index b_offset) noexcept {
    return a_offset <= b_offset ? TreePair{&a, &b, a_offset, b_offset} : TreePair{&b, &a, b_offset, a_offset};
}

inline int seed_trees(const MeshTree& a, Index a_offset, const MeshTree& b, Index b_offset,
                      const std::atomic<bool>& token, TraversalStats& initial, std::vector<Pair>& roots,
                      unsigned target = 128) {
    if (cancelled(token)) return 1;
    const auto job = order_pair(a, a_offset, b, b_offset);
    if (!job.valid() || target < 1 || target > 2048) return -2;
    if (job.empty()) {
        roots.clear();
        return 0;
    }
    const auto& left = job.left->nodes;
    const auto& right = job.right->nodes;
    try {
        std::vector<Pair> pending{{0, 0}};
        std::vector<Pair> next;
        for (unsigned depth = 0; depth < 12 && pending.size() < target; ++depth) {
            next.clear();
            bool split_any = false;
            for (const auto root : pending) {
                if ((initial.nodes & 1023) == 0 && cancelled(token)) return 1;
                const auto& first = left[root[0]];
                const auto& second = right[root[1]];
                if (first.is_leaf() && second.is_leaf()) {
                    next.push_back(root);
                } else {
                    if (++initial.nodes > max_visits) return -3;
                    if (!overlaps(first.box, second.box)) continue;
                    split_tree_nodes(left, right, job.self(), root, next);
                    split_any = true;
                }
            }
            pending.swap(next);
            if (!split_any) break;
        }
        if (cancelled(token)) return 1;
        roots = std::move(pending);
        return 0;
    } catch (...) {
        return -3;
    }
}

template<class Emit>
int walk_subtree(const MeshTree& a, Index a_offset, const MeshTree& b, Index b_offset, Pair root,
                 const std::atomic<bool>& token, TraversalStats& stats, Emit&& emit) {
    if (cancelled(token)) return 1;
    const auto job = order_pair(a, a_offset, b, b_offset);
    if (!job.valid()) return -2;
    if (job.empty()) return 0;
    const auto& left = *job.left;
    const auto& right = *job.right;
    if (root[0] >= left.nodes.size() || root[1] >= right.nodes.size()) return -2;

    try {
        std::vector<Pair> stack{root};
        while (!stack.empty()) {
            if ((stats.nodes & 1023) == 0 && cancelled(token)) return 1;
            if (++stats.nodes > max_visits) return -3;
            const auto pair = stack.back();
            stack.pop_back();
            const auto& first_node = left.nodes[pair[0]];
            const auto& second_node = right.nodes[pair[1]];
            if (!overlaps(first_node.box, second_node.box)) continue;
            if (!first_node.is_leaf() || !second_node.is_leaf()) {
                split_tree_nodes(left.nodes, right.nodes, job.self(), pair, stack);
                continue;
            }
            const bool diagonal = job.self() && pair[0] == pair[1];
            for (Index i = first_node.begin; i < first_node.end; ++i) {
                for (Index j = diagonal ? i + 1 : second_node.begin; j < second_node.end; ++j) {
                    if (++stats.leaf_tests > max_visits) return -3;
                    const auto x = left.order[i].row;
                    const auto y = right.order[j].row;
                    const auto& first = left.triangles[x];
                    const auto& second = right.triangles[y];
                    if (!overlaps(first.box, second.box)) continue;
                    if (++stats.candidates > max_candidates) return -3;
                    const auto id_x = job.left_offset + x;
                    const auto id_y = job.right_offset + y;
                    if (id_x < id_y) emit(Pair{id_x, id_y}, first, second);
                    else emit(Pair{id_y, id_x}, second, first);
                }
            }
        }
        return cancelled(token) ? 1 : 0;
    } catch (...) {
        return -3;
    }
}

template<class Emit>
int walk_trees(const MeshTree& left, Index left_offset, const MeshTree& right, Index right_offset,
               const std::atomic<bool>& token, TraversalStats& stats, Emit&& emit) {
    return walk_subtree(left, left_offset, right, right_offset, {0, 0}, token, stats, emit);
}
}
}

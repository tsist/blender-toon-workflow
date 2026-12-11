// SPDX-License-Identifier: GPL-3.0-or-later
// Included beside the existing World ABI, narrow phase, and topology builder.

namespace mesh_scene {
struct Piece {
    std::atomic<bool> cancelled{false};
    mesh_pipeline::MeshTree tree;
    std::vector<std::int64_t> indices;
    std::uint64_t vertex_count = 0;
    std::int64_t face_offset = 0;
    bool ready = false;
};

struct Offset {
    std::uint64_t triangles;
    std::uint64_t vertices;
};

struct Pack {
    std::size_t mesh;
    Index begin;
    Index end;
};

int prepare(Piece& piece, const WorldInput& mesh) {
    if (piece.cancelled.load(std::memory_order_relaxed)) return 1;
    if (piece.ready || mesh.triangle_count > max_triangles || mesh.vertex_count > std::uint64_t(INT64_MAX)
        || (mesh.triangle_count && (!mesh.triangles || !mesh.vertices))
        || (mesh.value_bytes != 4 && mesh.value_bytes != 8)
        || (mesh.index_bytes != 4 && mesh.index_bytes != 8)
        || mesh.face_offset < 0 || mesh.triangle_count > std::uint64_t(INT64_MAX-mesh.face_offset)) return -2;
    if (mesh.vertex_count > SIZE_MAX/(3*mesh.value_bytes)) return -2;

    piece.indices.resize(mesh.triangle_count*3);
    const auto status = mesh_pipeline::build_tree(piece.tree, static_cast<Index>(mesh.triangle_count),
        piece.cancelled, [&](std::array<Vec, 3>& vertices, Index local) {
            for (unsigned corner = 0; corner < 3; ++corner) {
                const auto ordinal = std::uint64_t(local)*3+corner;
                const auto index = mesh.index_bytes == 4
                    ? static_cast<const std::int32_t*>(mesh.triangles)[ordinal]
                    : static_cast<const std::int64_t*>(mesh.triangles)[ordinal];
                if (index < 0 || static_cast<std::uint64_t>(index) >= mesh.vertex_count) return false;
                vertices[corner] = read_vertex(mesh, static_cast<std::uint64_t>(index));
                piece.indices[ordinal] = index;
            }
            return true;
        });
    if (status) return status;
    piece.vertex_count = mesh.vertex_count;
    piece.face_offset = mesh.face_offset;
    piece.ready = true;
    return 0;
}

void pack_columns(const Piece& mesh, const Offset& offset, const Pack& pack, const WorldColumns& columns) {
    for (auto local = pack.begin; local < pack.end; ++local) {
        const auto row = offset.triangles+local;
        const auto& vertices = mesh.tree.triangles[local].vertices;
        std::memcpy(columns.triangles+row*9, vertices.data(), sizeof(vertices));
        for (unsigned corner = 0; corner < 3; ++corner)
            columns.vertices[row*3+corner] = static_cast<std::int64_t>(offset.vertices) + mesh.indices[local*3+corner];
        columns.references[row*2] = static_cast<std::int64_t>(pack.mesh);
        columns.references[row*2+1] = local;
        columns.tags[row] = mesh.face_offset+local;
    }
}

struct Traversal {
    std::size_t left;
    std::size_t right;
    Pair nodes;
};

void merge_counts(Result& destination, const Result& source) {
    destination.nodes += source.nodes;
    destination.candidates += source.candidates;
    destination.leaf_tests += source.leaf_tests;
    destination.exact_worker_seconds += source.exact_worker_seconds;
    for (std::size_t i = 0; i < source.exact.size(); ++i) destination.exact[i] += source.exact[i];
}

void merge_columns(Result& destination, Result& source) {
    append(destination.pairs, source.pairs);
    append(destination.segments, source.segments);
    append(destination.masks, source.masks);
    append(destination.ambiguous, source.ambiguous);
    append(destination.ambiguous_axis, source.ambiguous_axis);
}

int finish(Job& job, const Piece* const* meshes, std::size_t mesh_count, const WorldColumns& columns,
           std::uint64_t count, unsigned threads) {
    job.result = {};
    if (job.cancelled.load(std::memory_order_relaxed)) return 1;

    std::vector<Offset> offsets;
    offsets.reserve(mesh_count+1);
    offsets.push_back({0, 0});
    std::vector<Pack> packs;
    std::vector<std::size_t> nonempty;
    for (std::size_t i = 0; i < mesh_count; ++i) {
        const auto* mesh = meshes[i];
        if (!mesh) return -2;
        if (mesh->cancelled.load(std::memory_order_relaxed)) return 1;
        if (!mesh->ready) return -2;
        const auto triangles = static_cast<Index>(mesh->tree.triangles.size());
        const auto previous = offsets.back();
        if (triangles > count-previous.triangles || mesh->vertex_count > std::uint64_t(INT64_MAX)-previous.vertices)
            return -2;
        offsets.push_back({previous.triangles+triangles, previous.vertices+mesh->vertex_count});
        if (triangles) nonempty.push_back(i);
        constexpr Index chunk = 4096;
        for (Index start = 0; start < triangles; start += chunk)
            packs.push_back({i, start, std::min(static_cast<Index>(start+chunk), triangles)});
    }
    if (count != offsets.back().triangles) return -2;

    Box scene;
    for (auto i : nonempty) join(scene, meshes[i]->tree.nodes.front().box);
    unsigned axis = 0;
    for (unsigned other = 1; other < 3; ++other)
        if (scene.hi[other]-scene.lo[other] > scene.hi[axis]-scene.lo[axis]) axis = other;
    auto bounds = [&](std::size_t mesh) -> const Box& { return meshes[mesh]->tree.nodes.front().box; };
    std::stable_sort(nonempty.begin(), nonempty.end(), [&](auto a, auto b) {
        return bounds(a).lo[axis] < bounds(b).lo[axis];
    });
    std::vector<Traversal> work;
    mesh_pipeline::TraversalStats seed_counts{};
    std::vector<Pair> seeds;
    for (std::size_t a = 0; a < nonempty.size(); ++a) {
        const auto first = nonempty[a];
        const auto& bound = bounds(first);
        for (std::size_t b = a; b < nonempty.size(); ++b) {
            if (job.cancelled.load(std::memory_order_relaxed)) return 1;
            const auto second = nonempty[b];
            const auto& other = bounds(second);
            if (other.lo[axis] > bound.hi[axis]) break;
            if (!overlaps(bound, other)) continue;
            const auto left = std::min(first, second), right = std::max(first, second);
            seeds.clear();
            const auto rc = mesh_pipeline::seed_trees(
                meshes[left]->tree, static_cast<Index>(offsets[left].triangles),
                meshes[right]->tree, static_cast<Index>(offsets[right].triangles),
                job.cancelled, seed_counts, seeds, 32);
            if (rc) return rc;
            if (work.size() + seeds.size() > max_triangles) return -3;
            for (const auto& root : seeds) work.push_back({left, right, root});
        }
    }

    const auto hardware = std::max(1u, std::thread::hardware_concurrency());
    threads = std::max(1u, std::min({threads, hardware, static_cast<unsigned>((count+4095)/4096)}));
    std::vector<Result> partial(threads);
    std::atomic<std::size_t> next{0};
    std::atomic<int> failure{0};
    std::atomic<std::uint64_t> checked{0};
    run_threads(threads, [&](unsigned worker) {
        auto& output = partial[worker];
        std::uint64_t allowance = 0;
        try {
            while (!failure.load(std::memory_order_relaxed) && !job.cancelled.load(std::memory_order_relaxed)) {
                const auto i = next.fetch_add(1, std::memory_order_relaxed);
                if (i < packs.size()) {
                    const auto& pack = packs[i];
                    pack_columns(*meshes[pack.mesh], offsets[pack.mesh], pack, columns);
                    continue;
                }
                if (i-packs.size() >= work.size()) return;
                const auto& task = work[i-packs.size()];
                mesh_pipeline::TraversalStats counters{};
                counters.nodes = output.nodes;
                counters.leaf_tests = output.leaf_tests;
                counters.candidates = output.candidates;
                const auto rc = mesh_pipeline::walk_subtree(
                    meshes[task.left]->tree, static_cast<Index>(offsets[task.left].triangles),
                    meshes[task.right]->tree, static_cast<Index>(offsets[task.right].triangles),
                    task.nodes, job.cancelled, counters,
                    [&](const Pair& ids, const Triangle& first, const Triangle& second) {
                        if (!allowance) {
                            constexpr std::uint64_t batch = 256;
                            if (failure.load(std::memory_order_relaxed)) throw TreeBuildCancelled{};
                            const auto used = checked.fetch_add(batch, std::memory_order_relaxed);
                            if (used >= max_candidates) throw TreeBuildCancelled{};
                            allowance = std::min<std::uint64_t>(batch, max_candidates-used);
                        }
                        --allowance;
                        intersect(first, second, ids, output);
                    });
                if (rc) {
                    failure.store(rc, std::memory_order_relaxed);
                    return;
                }
                output.nodes = counters.nodes;
                output.leaf_tests = counters.leaf_tests;
                output.candidates = counters.candidates;
            }
        } catch (...) {
            failure.store(-3, std::memory_order_relaxed);
        }
    });
    if (job.cancelled.load(std::memory_order_relaxed)) return 1;
    if (const auto status = failure.load(std::memory_order_relaxed)) return status;
    job.result.nodes = seed_counts.nodes;
    for (const auto& result : partial) merge_counts(job.result, result);
    if (job.result.nodes > max_visits || job.result.leaf_tests > max_visits
        || job.result.candidates > max_candidates) return -3;
    for (auto& result : partial) merge_columns(job.result, result);
    if (job.cancelled.load(std::memory_order_relaxed)) return 1;
    if (!finish_topology(job, count, columns.vertices)) return -3;
    return job.cancelled.load(std::memory_order_relaxed) ? 1 : 0;
}
}

// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cstdint>
#include <memory>
#include <new>
#include <vector>

#define TOON_EXPORT extern "C" __declspec(dllexport)

namespace {

using Index = std::int32_t;
using Long = std::int64_t;
using Key = std::uint64_t;
constexpr Index no_index = -1;
constexpr Index max_edges = 2'000'000;
constexpr Index max_loops = 8'000'000;
constexpr Index max_triangles = 4'000'000;

struct Input {
    const Index* edges;
    const Index* loop_edge;
    const Index* loop_vertex;
    const Index* face_start;
    const Index* face_total;
    const Index* triangles;
    const Index* triangle_loops;
    const Index* triangle_polygons;
    Index edge_count, loop_count, face_count, triangle_count;
};

struct Sizes {
    Index edges, extra_faces, face_indices, extra_triangles, triangle_indices;
};

struct Output {
    Index* edges;
    Index* counts32;
    Long* counts64;
    Index* faces0;
    Index* faces1;
    Index* corners0;
    Index* corners1;
    Index* triangle_supports;
    Long* triangle_edge_count;
    std::uint8_t* virtual_edges;
    Index* loop_faces;
    Index* face_records;
    Index* extra_faces;
    Index* triangle_records;
    Long* extra_triangles;
};

struct Pair { Index a, b; };
struct Edge {
    Pair endpoints{};
    Index count = 0;
    Index first_face = 0;
    Index last_face = 0;
    Pair first_loop{no_index, no_index};
    Pair last_loop{no_index, no_index};
    Pair support{no_index, no_index};
    Index triangles = 0;
};
struct Extra { Index edge, start, count; };

Key packed(Index a, Index b) {
    return (static_cast<Key>(std::min(a, b)) << 32) | static_cast<std::uint32_t>(std::max(a, b));
}

Pair unpack(Key key) {
    return {static_cast<Index>(key >> 32), static_cast<Index>(key & UINT64_C(0xffffffff))};
}

class Topology {
public:
    bool build(const Input& input);

    Sizes sizes() const noexcept {
        return {static_cast<Index>(edges_.size()), static_cast<Index>(face_records_.size()),
                static_cast<Index>(face_indices_.size()), static_cast<Index>(triangle_records_.size()),
                static_cast<Index>(triangle_indices_.size())};
    }

    void copy(const Output& out) const noexcept {
        for (std::size_t i = 0; i < edges_.size(); ++i) {
            const auto& edge = edges_[i];
            if (out.edges) put(out.edges, i, edge.endpoints);
            if (out.counts32) out.counts32[i] = edge.count;
            else out.counts64[i] = edge.count;
            out.faces0[i] = edge.first_face;
            out.faces1[i] = edge.last_face;
            put(out.corners0, i, edge.first_loop);
            put(out.corners1, i, edge.last_loop);
            put(out.triangle_supports, i, edge.support);
            out.triangle_edge_count[i] = edge.triangles;
            out.virtual_edges[i] = i >= original_edges_;
        }
        if (!loop_faces_.empty()) std::copy(loop_faces_.begin(), loop_faces_.end(), out.loop_faces);
        if (!face_indices_.empty()) std::copy(face_indices_.begin(), face_indices_.end(), out.extra_faces);
        if (!triangle_indices_.empty()) std::copy(triangle_indices_.begin(), triangle_indices_.end(), out.extra_triangles);
        put_extras(out.face_records, face_records_);
        put_extras(out.triangle_records, triangle_records_);
    }

private:
    static void put(Index* out, std::size_t i, Pair pair) {
        out[2*i] = pair.a;
        out[2*i+1] = pair.b;
    }

    static void put_extras(Index* out, const std::vector<Extra>& records) {
        for (std::size_t i = 0; i < records.size(); ++i) {
            const auto& row = records[i];
            out[3*i] = row.edge;
            out[3*i+1] = row.start;
            out[3*i+2] = row.count;
        }
    }

    bool valid_input(const Input& in) const;
    bool real_edges(const Input& in);
    bool triangle_edges(const Input& in);

    std::size_t original_edges_ = 0;
    std::vector<Edge> edges_;
    std::vector<Index> loop_faces_;
    std::vector<Extra> face_records_, triangle_records_;
    std::vector<Index> face_indices_, triangle_indices_;
};

struct Group {
    Key key;
    Index first = no_index, last = no_index, count = 0;
    Index real = no_index, overflow = no_index;
};

class Groups {
public:
    explicit Groups(std::size_t estimate) {
        groups_.reserve(estimate);
        std::size_t slots = 16;
        while (slots < estimate + estimate / 2) slots *= 2;
        table_.assign(slots, 0);
    }

    Index ensure(Key key) {
        auto location = lookup(key);
        if (table_[location]) return table_[location] - 1;
        if ((groups_.size() + 1) * 3 >= table_.size() * 2) {
            double_table();
            location = lookup(key);
        }
        const auto row = static_cast<Index>(groups_.size());
        groups_.push_back({key});
        table_[location] = row + 1;
        return row;
    }

    void add_triangle(Key key, Index corner) {
        auto& row = groups_[ensure(key)];
        if (row.count == 0) row.first = corner;
        if (row.count == 2) {
            row.overflow = static_cast<Index>(overflow_.size());
            overflow_.push_back({row.first / 3, row.last / 3});
        }
        if (row.count >= 2) overflow_[row.overflow].push_back(corner / 3);
        ++row.count;
        row.last = corner;
    }

    Group& operator[](Index id) { return groups_[id]; }
    const std::vector<Group>& data() const { return groups_; }
    const std::vector<Index>& extra(Index offset) const { return overflow_[offset]; }

private:
    static Key hash(Key key) {
        // Mix both endpoint fields before masking into the power-of-two table.
        key ^= key >> 30;
        key *= UINT64_C(0xbf58476d1ce4e5b9);
        key ^= key >> 27;
        key *= UINT64_C(0x94d049bb133111eb);
        return key ^ (key >> 31);
    }

    std::size_t lookup(Key key) const {
        const auto mask = table_.size() - 1;
        auto position = static_cast<std::size_t>(hash(key)) & mask;
        while (table_[position] && groups_[table_[position] - 1].key != key)
            position = (position + 1) & mask;
        return position;
    }

    void double_table() {
        table_.assign(table_.size()*2, 0);
        for (std::size_t i = 0; i < groups_.size(); ++i)
            table_[lookup(groups_[i].key)] = static_cast<Index>(i + 1);
    }

    std::vector<Index> table_;
    std::vector<Group> groups_;
    std::vector<std::vector<Index>> overflow_;
};

bool Topology::valid_input(const Input& in) const {
    if (in.edge_count < 0 || in.edge_count > max_edges || in.loop_count < 0 || in.loop_count > max_loops ||
        in.face_count < 0 || in.face_count > in.loop_count || in.triangle_count < 0 ||
        in.triangle_count > max_triangles) return false;
    if (in.edge_count && !in.edges) return false;
    if (in.loop_count && (!in.loop_edge || !in.loop_vertex)) return false;
    if (in.face_count && (!in.face_start || !in.face_total)) return false;
    if (in.triangle_count && (!in.triangles || !in.triangle_loops || !in.triangle_polygons)) return false;

    Index next = 0;
    for (Index i = 0; i < in.face_count; ++i) {
        if (in.face_start[i] != next || in.face_total[i] < 3 || in.face_total[i] > in.loop_count - next)
            return false;
        next += in.face_total[i];
    }
    return next == in.loop_count;
}

bool Topology::real_edges(const Input& in) {
    edges_.resize(in.edge_count);
    loop_faces_.resize(in.loop_count);
    for (Index i = 0; i < in.edge_count; ++i) {
        const Index a = in.edges[2*i], b = in.edges[2*i+1];
        if (a < 0 || b < 0) return false;
        edges_[i].endpoints = {a, b};
    }
    for (Index face = 0; face < in.face_count; ++face) {
        const auto first = in.face_start[face];
        const auto end = first + in.face_total[face];
        for (Index corner = first; corner < end; ++corner) {
            const auto edge_id = in.loop_edge[corner];
            if (edge_id < 0 || edge_id >= in.edge_count || in.loop_vertex[corner] < 0) return false;
            auto& edge = edges_[edge_id];
            Pair pair{corner, corner+1 == end ? first : corner+1};
            if (in.loop_vertex[corner] != edge.endpoints.a) std::swap(pair.a, pair.b);
            loop_faces_[corner] = face;
            if (!edge.count++) {
                edge.first_face = face;
                edge.first_loop = pair;
            }
            edge.last_face = face;
            edge.last_loop = pair;
        }
    }

    Index extra_size = 0;
    for (Index id = 0; id < in.edge_count; ++id) {
        const auto count = edges_[id].count;
        if (count <= 2) continue;
        face_records_.push_back({id,extra_size,count});
        extra_size += count;
    }
    if (face_records_.empty()) return true;
    face_indices_.resize(extra_size);
    std::vector<Index> next(in.edge_count, no_index);
    for (const auto& row : face_records_) next[row.edge] = row.start;
    for (Index corner = 0; corner < in.loop_count; ++corner) {
        auto& position = next[in.loop_edge[corner]];
        if (position != no_index) face_indices_[position++] = loop_faces_[corner];
    }
    return true;
}

bool Topology::triangle_edges(const Input& in) {
    if (!in.triangle_count) return true;
    Groups groups(static_cast<std::size_t>(in.edge_count) + in.triangle_count/2);
    std::vector<Index> original(in.edge_count);
    for (Index edge = 0; edge < in.edge_count; ++edge) {
        const auto pair = edges_[edge].endpoints;
        const auto id = groups.ensure(packed(pair.a, pair.b));
        original[edge] = id;
        groups[id].real = edge;
    }
    for (Index triangle = 0; triangle < in.triangle_count; ++triangle) {
        const auto face = in.triangle_polygons[triangle];
        if (face < 0 || face >= in.face_count) return false;
        const auto first = in.face_start[face], end = first + in.face_total[face];
        const auto row = in.triangles + 3*triangle;
        const auto loops = in.triangle_loops + 3*triangle;
        for (Index side = 0; side < 3; ++side) {
            if (loops[side] < first || loops[side] >= end || row[side] != in.loop_vertex[loops[side]])
                return false;
        }
        groups.add_triangle(packed(row[0], row[1]), 3*triangle);
        groups.add_triangle(packed(row[1], row[2]), 3*triangle+1);
        groups.add_triangle(packed(row[2], row[0]), 3*triangle+2);
    }

    std::vector<Index> virtual_groups, extra_groups;
    for (std::size_t i = 0; i < groups.data().size(); ++i) {
        const auto& row = groups.data()[i];
        if (row.real == no_index) virtual_groups.push_back(static_cast<Index>(i));
        if (row.count > 2) extra_groups.push_back(static_cast<Index>(i));
    }
    const auto by_key = [&](Index a, Index b) { return groups[a].key < groups[b].key; };
    std::sort(virtual_groups.begin(), virtual_groups.end(), by_key);
    std::sort(extra_groups.begin(), extra_groups.end(), by_key);
    edges_.reserve(edges_.size() + virtual_groups.size());
    const auto support = [](Edge& edge, const Group& group) {
        if (group.count) edge.support = {group.first / 3, group.last / 3};
        edge.triangles = group.count;
    };
    std::vector<Index> next;
    if (!extra_groups.empty()) {
        next.assign(in.edge_count, no_index);
        // Group.real becomes a linked list head in real edge order.
        for (const auto id : extra_groups) groups[id].real = no_index;
    }
    for (Index edge = in.edge_count; edge-- > 0;) {
        auto& row = groups[original[edge]];
        support(edges_[edge], row);
        if (row.count > 2) {
            next[edge] = row.real;
            row.real = edge;
        }
    }
    const auto virtual_corners = [&](Index corner, Index first_vertex) {
        const auto row = in.triangle_loops + 3*(corner / 3);
        const auto side = corner % 3;
        Pair loops{row[side], row[(side + 1) % 3]};
        if (in.loop_vertex[loops.a] != first_vertex) std::swap(loops.a, loops.b);
        return loops;
    };
    for (const auto id : virtual_groups) {
        auto& row = groups[id];
        Edge edge{};
        edge.endpoints = unpack(row.key);
        support(edge, row);
        edge.count = row.count;
        edge.first_face = in.triangle_polygons[edge.support.a];
        edge.last_face = in.triangle_polygons[edge.support.b];
        edge.first_loop = virtual_corners(row.first, edge.endpoints.a);
        edge.last_loop = virtual_corners(row.last, edge.endpoints.a);
        row.real = static_cast<Index>(edges_.size());
        edges_.push_back(edge);
    }
    for (const auto id : extra_groups) {
        const auto& row = groups[id];
        const auto& entries = groups.extra(row.overflow);
        for (auto owner = row.real; owner != no_index; owner = owner < in.edge_count ? next[owner] : no_index) {
            if (triangle_indices_.size() + entries.size() > INT32_MAX) throw std::bad_alloc();
            triangle_records_.push_back({owner, static_cast<Index>(triangle_indices_.size()),
                                         static_cast<Index>(entries.size())});
            triangle_indices_.insert(triangle_indices_.end(), entries.begin(), entries.end());
        }
    }
    return true;
}

bool Topology::build(const Input& in) {
    if (!valid_input(in)) return false;
    original_edges_ = static_cast<std::size_t>(in.edge_count);
    return real_edges(in) && triangle_edges(in);
}

} // namespace

TOON_EXPORT void* toon_outline_topology_build(const Input* input, Sizes* sizes, Index* error) noexcept {
    if (!input || !sizes || !error) return nullptr;
    *error = 0;
    try {
        auto topology = std::make_unique<Topology>();
        if (!topology->build(*input)) {
            *error = 1;
            return nullptr;
        }
        *sizes = topology->sizes();
        return topology.release();
    } catch (const std::bad_alloc&) {
        *error = 2;
    } catch (...) {
        *error = 3;
    }
    return nullptr;
}

TOON_EXPORT void toon_outline_topology_copy(const void* topology, const Output* output) noexcept {
    if (topology && output) static_cast<const Topology*>(topology)->copy(*output);
}

TOON_EXPORT void toon_outline_topology_free(void* topology) noexcept {
    delete static_cast<Topology*>(topology);
}

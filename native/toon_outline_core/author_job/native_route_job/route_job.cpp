// SPDX-License-Identifier: GPL-3.0-or-later
// Detached edge predicates, priority ownership and ordered sparse Line selections.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

namespace {
using I = std::int64_t;
using U8 = std::uint8_t;
using U16 = std::uint16_t;
using I8 = std::int8_t;
using I32 = std::int32_t;

enum Mode : I32 { legacy, wire, explicit_edge };
enum Category : I32 { outline, smooth, material, selected, normal_angle, wireframe, object };

struct Group {
    const U8* faces;
    I32 first, last, mode, whole;
};

struct Rule {
    double minimum, maximum;
    I32 category, include_open, partition;
};

struct Output {
    I32 group, first, last, kinds;
};

struct Input {
    const I* counts;
    const I* faces0;
    const I* faces1;
    const I8* kinds;
    const U8* facing;
    const U8* silhouette;
    const U8* smoothing;
    const U8* material;
    const U8* selected;
    const U8* parent;
    const U8* object_open;
    const double* angle;
    const Group* groups;
    const Rule* rules;
    const I32* output_rules;
    const Output* outputs;
    I edges, faces, original, group_count, rule_count, output_rule_count, output_count;
    I32 enabled_kinds, workers;
};

struct View {
    const I8* kinds;
    const I32* owners;
    const I8* sides;
    const I* offsets;
    const I* ids;
    const I8* selected_sides;
    const I8* selected_kinds;
    const U16* bits;
    I rows, status;
};

struct Result {
    std::vector<I8> kinds, sides, selected_sides, selected_kinds;
    std::vector<I32> owners;
    std::vector<I> offsets, ids;
    std::vector<U16> bits;

    View view() const noexcept {
        return {kinds.data(), owners.data(), sides.data(), offsets.data(), ids.data(),
                selected_sides.data(), selected_kinds.data(), bits.data(), static_cast<I>(ids.size()), 1};
    }

    void discard_dense() noexcept {
        std::vector<I8>().swap(kinds);
        std::vector<I32>().swap(owners);
        std::vector<I8>().swap(sides);
    }
};

constexpr U16 category_bits[]{1, 8, 16, 32, 64, 128, 2};
constexpr U16 legacy_bits[]{0, 1, 1, 8, 32};
constexpr I max_rows = 4'000'000;

bool cancelled(const std::atomic<bool>* token) noexcept {
    return token && token->load(std::memory_order_relaxed);
}

bool valid(const Input& input) noexcept {
    if (input.edges < 0 || input.edges > 2'000'000 || input.faces < 0 ||
        input.original < 0 || input.original > input.edges ||
        input.group_count <= 0 || input.group_count > 64 ||
        input.rule_count < 0 || input.rule_count > 8192 ||
        input.output_rule_count < 0 || input.output_rule_count > 8192 ||
        input.output_count < 0 || input.output_count > 4096 ||
        input.workers < 1 || input.workers > 24 || (input.enabled_kinds & ~30) ||
        !input.groups || (input.edges && (!input.counts || !input.faces0 || !input.faces1 || !input.kinds)) ||
        (input.faces && !input.facing) || (input.rule_count && !input.rules) ||
        (input.output_rule_count && !input.output_rules) || (input.output_count && !input.outputs)) return false;
    for (I i = 0; i < input.group_count; ++i) {
        const auto& group = input.groups[i];
        if (group.mode < legacy || group.mode > explicit_edge || group.first < 0 ||
            group.last < group.first || group.last > input.rule_count ||
            (group.whole != 0 && group.whole != 1)) return false;
    }
    for (I i = 0; i < input.rule_count; ++i) {
        const auto& rule = input.rules[i];
        if (rule.category < outline || rule.category > object) return false;
        if (rule.partition && (rule.category == object || rule.category == outline)) {
            if (!input.parent || !input.object_open) return false;
        } else {
            if ((rule.category == outline && !input.silhouette) ||
                (rule.category == smooth && !input.smoothing) ||
                (rule.category == material && !input.material) ||
                (rule.category == selected && !input.selected) ||
                (rule.category == normal_angle && !input.angle)) return false;
        }
    }
    for (I i = 0; i < input.output_count; ++i) {
        const auto& output = input.outputs[i];
        if (output.group < 0 || output.group >= input.group_count || output.first < 0 ||
            output.last < output.first || output.last > input.output_rule_count || (output.kinds & ~30))
            return false;
        const auto& group = input.groups[output.group];
        for (I j = output.first; j < output.last; ++j) {
            const I32 rule = input.output_rules[j];
            if (rule < group.first || rule >= group.last) return false;
        }
    }
    return true;
}

bool matches(const Input& input, const Rule& rule, I edge) noexcept {
    if (rule.partition && (rule.category == outline || rule.category == object))
        return input.parent[edge] && (rule.include_open || !input.object_open[edge]);
    switch (rule.category) {
        case outline: return input.silhouette[edge] || (rule.include_open && input.counts[edge] == 1);
        case smooth: return input.smoothing[edge];
        case material: return input.material[edge];
        case selected: return input.selected[edge];
        case normal_angle: return edge < input.original && input.counts[edge] == 2 &&
                                  input.angle[edge] >= rule.minimum && input.angle[edge] <= rule.maximum;
        default: return edge < input.original;
    }
}

bool owns(const Input& input, const Group& group, I edge, I8 kind) noexcept {
    if (group.mode == legacy) return kind != 0;
    if (group.mode == wire) return edge < input.original;
    for (I rule = group.first; rule < group.last; ++rule)
        if (matches(input, input.rules[rule], edge)) return true;
    return false;
}

bool assign(const Input& input, Result& result, I edge) noexcept {
    const auto raw = input.kinds[edge];
    const auto left = input.faces0[edge], right = input.faces1[edge];
    const auto count = input.counts[edge];
    if (raw < 0 || raw > 4 || count < 0 ||
        (input.faces ? (left < 0 || left >= input.faces || right < 0 || right >= input.faces) : count != 0))
        return false;
    const auto kind = static_cast<I8>((input.enabled_kinds & (1 << raw)) ? raw : 0);
    result.kinds[edge] = kind;
    for (I group = 0; group < input.group_count; ++group) {
        const auto& rule = input.groups[group];
        bool left_member = rule.whole != 0, right_member = left_member;
        if (!left_member && rule.faces && count) {
            left_member = rule.faces[left] != 0;
            right_member = rule.faces[right] != 0;
        }
        if (!(left_member || right_member) || !owns(input, rule, edge, kind)) continue;
        result.owners[edge] = static_cast<I32>(group);
        result.sides[edge] = right_member && (!left_member ||
            (input.faces && input.facing[right] && !input.facing[left]));
        break;
    }
    return true;
}

U16 selection(const Input& input, const Output& output, I edge, I8 kind) noexcept {
    const auto& group = input.groups[output.group];
    if (group.mode == legacy) return (output.kinds & (1 << kind)) ? legacy_bits[kind] : 0;
    if (group.mode == wire) return 128;
    U16 bits = 0;
    for (I i = output.first; i < output.last; ++i) {
        const auto& rule = input.rules[input.output_rules[i]];
        if (matches(input, rule, edge)) bits |= category_bits[rule.category];
    }
    return bits;
}

bool run(const Input& input, Result& result, const std::atomic<bool>* token) {
    result.kinds.resize(input.edges);
    result.owners.resize(input.edges, -1);
    result.sides.resize(input.edges);
    std::atomic<bool> invalid{false};
    #pragma omp parallel for schedule(static) num_threads(input.workers) if(input.edges >= 32768)
    for (I edge = 0; edge < input.edges; ++edge) {
        if (cancelled(token)) continue;
        if (!assign(input, result, edge)) invalid.store(true, std::memory_order_relaxed);
    }
    if (invalid.load(std::memory_order_relaxed) || cancelled(token)) return false;

    std::vector<I> group_offsets(input.group_count + 1);
    for (I edge = 0; edge < input.edges; ++edge) {
        if ((edge & 1023) == 0 && cancelled(token)) return false;
        const auto group = result.owners[edge];
        if (group >= 0) ++group_offsets[group+1];
    }
    for (I i = 1; i <= input.group_count; ++i) group_offsets[i] += group_offsets[i-1];
    auto cursor = group_offsets;
    std::vector<I32> edges(static_cast<std::size_t>(group_offsets.back()));
    for (I edge = 0; edge < input.edges; ++edge) {
        if ((edge & 1023) == 0 && cancelled(token)) return false;
        const auto group = result.owners[edge];
        if (group >= 0) edges[cursor[group]++] = static_cast<I32>(edge);
    }

    result.offsets.resize(input.output_count + 1);
    #pragma omp parallel for schedule(dynamic,1) num_threads(input.workers) if(input.edges >= 32768)
    for (I i = 0; i < input.output_count; ++i) {
        const auto& out = input.outputs[i];
        I count = 0;
        for (I j = group_offsets[out.group]; j < group_offsets[out.group+1]; ++j) {
            if ((j & 255) == 0 && cancelled(token)) break;
            const auto edge = edges[j];
            count += selection(input, out, edge, result.kinds[edge]) != 0;
        }
        result.offsets[i+1] = count;
    }
    if (cancelled(token)) return false;
    for (I i = 1; i <= input.output_count; ++i) {
        result.offsets[i] += result.offsets[i-1];
        if (result.offsets[i] > max_rows) return false;
    }
    const auto rows = static_cast<std::size_t>(result.offsets.back());
    result.ids.resize(rows);
    result.selected_sides.resize(rows);
    result.selected_kinds.resize(rows);
    result.bits.resize(rows);
    #pragma omp parallel for schedule(dynamic,1) num_threads(input.workers) if(input.edges >= 32768)
    for (I i = 0; i < input.output_count; ++i) {
        const auto& out = input.outputs[i];
        const auto mode = input.groups[out.group].mode;
        I index = result.offsets[i];
        for (I j = group_offsets[out.group]; j < group_offsets[out.group+1]; ++j) {
            if ((j & 255) == 0 && cancelled(token)) break;
            const auto edge = edges[j];
            const auto kind = result.kinds[edge];
            const auto bits = selection(input, out, edge, kind);
            if (!bits) continue;
            result.ids[index] = edge;
            result.selected_sides[index] = result.sides[edge];
            result.selected_kinds[index] = mode == explicit_edge ? 7 : mode == wire ? 6 : kind;
            result.bits[index++] = bits;
        }
    }
    return !cancelled(token);
}
void* submit(const Input* input, const std::atomic<bool>* token,
             View* output, bool sparse) noexcept {
    if (!output) return nullptr;
    *output = {};
    if (cancelled(token)) { output->status = -1; return nullptr; }
    if (!input || !valid(*input)) return nullptr;
    try {
        auto result = std::make_unique<Result>();
        if (run(*input, *result, token)) {
            if (sparse) result->discard_dense();
            *output = result->view();
            return result.release();
        }
    } catch (const std::bad_alloc&) { return nullptr; }
    if (cancelled(token)) output->status = -1;
    return nullptr;
}
}  // namespace

extern "C" __declspec(dllexport) std::uint32_t toon_author_route_abi() noexcept { return 1; }

extern "C" __declspec(dllexport) void* toon_author_route_job(
        const Input* input, const std::atomic<bool>* token, View* output) noexcept {
    return submit(input, token, output, false);
}

extern "C" __declspec(dllexport) void* toon_author_route_sparse_job(
        const Input* input, const std::atomic<bool>* token, View* output) noexcept {
    return submit(input, token, output, true);
}

extern "C" __declspec(dllexport) void toon_author_route_release(void* result) noexcept {
    delete static_cast<Result*>(result);
}

// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <emmintrin.h>
#include <limits>
#include <list>
#include <functional>
#include <cstring>
#include <intrin.h>
#include <unordered_map>
#include <vector>

namespace {
using I = std::int64_t;
constexpr double epsilon = std::numeric_limits<double>::epsilon();
constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr I max_batch_pairs = 250'000;
constexpr I max_batch_edges = 256;
constexpr I pair_chunk = 8192;
static_assert(sizeof(void*) == 8 && sizeof(I) == 8 && sizeof(double) == 8
              && std::numeric_limits<double>::is_iec559);

bool binary64_environment() {
    // MXCSR rounding, flush-to-zero and denormals-are-zero must match NumPy.
    return std::fegetround() == FE_TONEAREST && !(_mm_getcsr() & 0xe040);
}

bool valid_offsets(const I* offsets, I edges, I pairs) {
    if (offsets[0] != 0 || offsets[edges] != pairs) return false;
    for (I edge = 0; edge < edges; ++edge) {
        if (offsets[edge] > offsets[edge + 1]) return false;
    }
    return true;
}

struct Point {
    double x, y;
};

Point at(const double* data, I index) {
    return {data[2 * index], data[2 * index + 1]};
}

Point difference(Point left, Point right) {
    return {left.x - right.x, left.y - right.y};
}

double cross(Point a, Point b) {
    const double product_x = a.x * b.y;
    const double product_y = a.y * b.x;
    return product_x - product_y;
}

bool cross_certain(Point a, Point b, double value) {
    const double error = (64.0 * epsilon) * (std::fabs(a.x * b.y) + std::fabs(a.y * b.x));
    return std::isfinite(value) && std::isfinite(error) && std::fabs(value) > error;
}

bool known_zero(Point a, Point b, Point p) {
    return (a.x == b.x && b.x == p.x) || (a.y == b.y && b.y == p.y)
        || (p.x == a.x && p.y == a.y) || (p.x == b.x && p.y == b.y);
}

// Match the binary64 NumPy clip, allowing a collapsed row only when an
// outward root bracket or a previously empty interval proves no positive span.
bool clip(double f0, double f1, double& lo, double& hi, bool& alive) {
    if (!(std::isfinite(f0) && std::isfinite(f1))) {
        return false;
    }
    bool negative0 = f0 < 0.0;
    bool negative1 = f1 < 0.0;
    alive = !(negative0 && negative1);
    if (negative0 != negative1) {
        double divisor = f0 - f1;
        double root = f0 / divisor;
        bool uncertain_root = f0 != 0.0 && f1 != 0.0;
        if (uncertain_root && !(std::isfinite(divisor) && root > 0.0 && root < 1.0)) {
            return false;
        }
        // np.maximum / np.minimum select the second operand for equal zeros.
        double new_lo = negative0 ? (lo > root ? lo : root) : lo;
        double new_hi = negative1 ? (hi < root ? hi : root) : hi;
        if (uncertain_root && alive && new_hi <= new_lo && lo < hi) {
            // Most disjoint collapses are distant by at least a full epsilon
            // band. Expand around the quotient using the valid binary64 bound
            // for one normal denominator addition and one normal division.
            // Otherwise use explicit outward neighbours, or defer to Python.
            double band = (16.0 * epsilon) * root;
            bool normal = std::isnormal(divisor) && std::isnormal(root) && std::isnormal(band);
            if (!(normal && (negative0 ? hi < root - band : lo > root + band))) {
                double magnitude = std::fabs(divisor);
                double neighbor = std::nextafter(magnitude, negative0 ? infinity : 0.0);
                if (!std::isfinite(neighbor) || neighbor <= 0.0) {
                    return false;
                }
                double outer = std::nextafter(std::fabs(f0) / neighbor, negative0 ? -infinity : infinity);
                if (!(negative0 ? hi <= outer : lo >= outer)) {
                    return false;
                }
            }
        }
        lo = new_lo;
        hi = new_hi;
    }
    alive = alive && hi > lo;
    return true;
}

int solve(const double* tri, const I* vertices, const double* z, const double* ends,
          const double* depths, const double* interval, double near_plane, double far_plane,
          double* output, std::uint8_t& proven_zeros) {
    Point a = at(tri, 0), b = at(tri, 1), c = at(tri, 2);
    Point ab = difference(b, a), ac = difference(c, a);
    double det = cross(ab, ac);
    if (!cross_certain(ab, ac, det)) {
        return 2;
    }
    double lo = interval[0], hi = interval[1];
    bool live = true;
    for (I k = 0; k < 3; ++k) {
        I next = (k + 1) % 3;
        bool forward = vertices[k] < vertices[next];
        Point left = at(tri, forward ? k : next), right = at(tri, forward ? next : k);
        Point e = difference(right, left);
        double orientation = (forward ? 1.0 : -1.0) * (det > 0.0 ? 1.0 : -1.0);
        double f[2];
        for (I endpoint = 0; endpoint < 2; ++endpoint) {
            Point p = at(ends, endpoint);
            Point q = difference(p, left);
            double value = cross(e, q);
            if (!std::isfinite(value)) {
                return 2;
            }
            if (live && !cross_certain(e, q, value)) {
                if (!known_zero(left, right, p)) {
                    return 2;
                }
                value = 0.0;
                ++proven_zeros;
            }
            f[endpoint] = value * orientation;
        }
        bool ok;
        if (!clip(f[0], f[1], lo, hi, ok)) {
            return 2;
        }
        live = live && ok;
    }
    if (!live) {
        return 0;
    }

    double da = z[1] - z[0], db = z[2] - z[0];
    double largest_depth = std::max({std::fabs(z[0]), std::fabs(z[1]), std::fabs(z[2])});
    double gap[2];
    for (I endpoint = 0; endpoint < 2; ++endpoint) {
        Point ap = difference(at(ends, endpoint), a);
        double u = cross(ap, ac) / det;
        double v = cross(ab, ap) / det;
        double t0 = z[0] - depths[endpoint], t1 = u * da, t2 = v * db;
        gap[endpoint] = (t0 + t1) + t2;
        double error = (256.0 * epsilon)
            * (((std::fabs(t0) + std::fabs(t1)) + std::fabs(t2)) + largest_depth);
        if (!(std::isfinite(gap[endpoint]) && std::isfinite(error) && std::fabs(gap[endpoint]) > error)) {
            return 2;
        }
    }
    double d0 = gap[0] + depths[0], d1 = gap[1] + depths[1];
    bool near_ok, far_ok;
    if (!clip(d0 - near_plane, d1 - near_plane, lo, hi, near_ok)
            || !clip(far_plane - d0, far_plane - d1, lo, hi, far_ok)) {
        return 2;
    }
    if (!(near_ok && far_ok)) {
        return 0;
    }
    output[0] = lo;
    output[1] = hi;
    output[2] = gap[0];
    output[3] = gap[1];
    return 1;
}

struct Span {
    double start, end;
};

struct IndexedSpan {
    Span span;
    I index;
};
}

extern "C" __declspec(dllexport) std::uint32_t native_intervals_abi() {
    return 1;
}

extern "C" __declspec(dllexport) int clip_pairs(
    I count, I triangles, I edges, const I* ids, const I* owners, const double* xy, const I* vertices, const double* z,
    const double* ends, const double* depths, const double* intervals, double near_plane, double far_plane,
    std::uint8_t* state, std::uint8_t* proven_zeros, double* output)
{
    if (count <= 0 || count > pair_chunk || triangles <= 0 || triangles > std::numeric_limits<I>::max() / 6
            || edges <= 0 || edges > max_batch_pairs || !binary64_environment()) return 0;
    for (I row = 0; row < count; ++row) {
        I triangle = ids[row], owner = owners[row];
        if (triangle < 0 || triangle >= triangles || owner < 0 || owner >= edges) return 0;
        std::uint8_t zeros = 0;
        state[row] = static_cast<std::uint8_t>(solve(xy + 6 * triangle, vertices + 3 * triangle, z + 3 * triangle,
            ends + 4 * owner, depths + 2 * owner, intervals + 2 * owner, near_plane, far_plane, output + 4 * row, zeros));
        proven_zeros[row] = state[row] == 2 ? 0 : zeros;
    }
    return 1;
}

extern "C" __declspec(dllexport) int merge_edges(
    I count, I pairs, const I* starts, const double* lo, const double* hi, const std::uint8_t* front,
    const double* intervals, I limit, I blocked_capacity, I visible_capacity, I* blocked_offsets, I* visible_offsets,
    double* blocked_output, double* visible_output, std::uint8_t* failed)
{
    if (count <= 0 || count > max_batch_edges || pairs < 0 || pairs > max_batch_pairs || limit <= 0
            || blocked_capacity < pairs || visible_capacity < pairs + count
            || !valid_offsets(starts, count, pairs) || !binary64_environment()) return 0;
    try {
        I blocked_size = 0, visible_size = 0;
        blocked_offsets[0] = visible_offsets[0] = 0;
        std::vector<IndexedSpan> selected;
        for (I row = 0; row < count; ++row) {
            selected.clear();
            failed[row] = 0;
            const I blocked_start = blocked_size, visible_start = visible_size;
            for (I k = starts[row]; k < starts[row + 1]; ++k) {
                if (!front[k]) {
                    continue;
                }
                if (!(std::isfinite(lo[k]) && std::isfinite(hi[k]) && lo[k] <= hi[k])) {
                    failed[row] = 1;
                    break;
                }
                if (lo[k] < hi[k]) {
                    selected.push_back({{lo[k], hi[k]}, k});
                }
            }
            if (!failed[row]) {
                // Python tuple sorting is stable, including the sign bit of equal zeros.
                std::sort(selected.begin(), selected.end(), [](const IndexedSpan& a, const IndexedSpan& b) {
                    if (a.span.start != b.span.start) return a.span.start < b.span.start;
                    if (a.span.end != b.span.end) return a.span.end < b.span.end;
                    return a.index < b.index;
                });
                for (const IndexedSpan& value : selected) {
                    const Span& span = value.span;
                    if (blocked_size > blocked_start && span.start <= blocked_output[2 * blocked_size - 1]) {
                        if (span.end > blocked_output[2 * blocked_size - 1]) {
                            blocked_output[2 * blocked_size - 1] = span.end;
                        }
                    } else {
                        if (blocked_size >= blocked_capacity) return 0;
                        blocked_output[2 * blocked_size] = span.start;
                        blocked_output[2 * blocked_size + 1] = span.end;
                        ++blocked_size;
                    }
                }
                double cursor = intervals[2 * row], end = intervals[2 * row + 1];
                for (I k = blocked_start; k < blocked_size; ++k) {
                    double low = blocked_output[2 * k], high = blocked_output[2 * k + 1];
                    if (high <= cursor) continue;
                    if (low >= end) break;
                    if (low > cursor) {
                        if (visible_size >= visible_capacity) return 0;
                        visible_output[2 * visible_size] = cursor;
                        visible_output[2 * visible_size + 1] = low;
                        ++visible_size;
                    }
                    cursor = end <= high ? end : high;
                    if (cursor >= end) break;
                }
                if (cursor < end) {
                    if (visible_size >= visible_capacity) return 0;
                    visible_output[2 * visible_size] = cursor;
                    visible_output[2 * visible_size + 1] = end;
                    ++visible_size;
                }
                failed[row] = (blocked_size - blocked_start > limit || visible_size - visible_start > limit);
            }
            if (failed[row]) {
                blocked_size = blocked_start;
                visible_size = visible_start;
            }
            blocked_offsets[row + 1] = blocked_size;
            visible_offsets[row + 1] = visible_size;
        }
    } catch (...) {
        return 0;
    }
    return 1;
}

extern "C" __declspec(dllexport) int clip_back_edges(
    I edges, I pairs, I visible_count, const I* starts, const I* visible_offsets, const std::uint8_t* merge_failed,
    const double* lo, const double* hi, const double* g0, const double* g1,
    double* blo, double* bhi, std::uint8_t* back, std::uint8_t* failed)
{
    if (edges <= 0 || edges > max_batch_edges || pairs < 0 || pairs > max_batch_pairs
            || visible_count < 0 || visible_count > pairs + edges || !valid_offsets(starts, edges, pairs)
            || !valid_offsets(visible_offsets, edges, visible_count) || !binary64_environment()) return 0;
    for (I edge = 0; edge < edges; ++edge) {
        failed[edge] = 1;
        if (merge_failed[edge] || visible_offsets[edge] == visible_offsets[edge + 1] || starts[edge] == starts[edge + 1]) {
            continue;
        }
        failed[edge] = 0;
        for (I row = starts[edge]; row < starts[edge + 1]; ++row) {
            bool alive;
            double left = lo[row], right = hi[row];
            if (!clip(g0[row], g1[row], left, right, alive)) {
                failed[edge] = 1;
                break;
            }
            blo[row] = left;
            bhi[row] = right;
            back[row] = static_cast<std::uint8_t>(alive && !(g0[row] == 0.0 && g1[row] == 0.0));
        }
    }
    return 1;
}

namespace {
constexpr I max_hidden_pieces = 100'000;

struct Candidate {
    Span span;
    I triangle;
    I order;
};

struct Record {
    Span span;
    std::uint8_t category;
};

bool span_order(Span a, Span b) {
    return a.start < b.start || (a.start == b.start && a.end < b.end);
}

bool valid_span(Span s) {
    return std::isfinite(s.start) && std::isfinite(s.end) && s.start <= s.end;
}

bool map_span(Span screen, Span source, Span& result) {
    const double width = source.end - source.start;
    result.start = source.start + screen.start * width;
    result.end = source.start + screen.end * width;
    return std::isfinite(result.start) && std::isfinite(result.end) && result.end > result.start;
}

struct Inputs {
    const I* starts;
    const I* ids;
    const double* lo;
    const double* hi;
    const double* flo;
    const double* fhi;
    const std::uint8_t* front;
    const double* edges;
    const std::int32_t* edge_domain;
    const std::uint8_t* both_sides;
    const std::int32_t* domains;
    const std::int32_t* triangle_object;
    const std::int32_t* triangle_source;
    const I* object_triangles;
    const std::uint8_t* object_has_polygon;
    I triangles, objects, piece_limit;
};

struct Scratch {
    std::vector<Candidate> front_candidates, same_candidates;
    std::vector<Span> strict_front, same_domain, object_spans, visible, outline;
    std::vector<Record> hidden;
};

void order(std::vector<Candidate>& candidates) {
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& lhs, const Candidate& rhs) {
        if (span_order(lhs.span, rhs.span)) return true;
        if (span_order(rhs.span, lhs.span)) return false;
        // Preserve the tuple sort's stable ordering of numeric ties, including signed zero.
        return lhs.order < rhs.order;
    });
}

bool unite(const std::vector<Candidate>& candidates, std::vector<Span>& spans, I limit) {
    spans.clear();
    for (const Candidate& candidate : candidates) {
        const Span interval = candidate.span;
        if (interval.end == interval.start) continue;
        if (!spans.empty() && interval.start <= spans.back().end) {
            spans.back().end = std::max(spans.back().end, interval.end);
        } else {
            if (static_cast<I>(spans.size()) >= limit) return false;
            spans.push_back(interval);
        }
    }
    return true;
}

bool intersection(const std::vector<Span>& left, const std::vector<Span>& right,
                  std::vector<Span>& spans, I limit) {
    spans.clear();
    std::size_t i = 0, j = 0;
    while (i < left.size() && j < right.size()) {
        const Span overlap{std::max(left[i].start, right[j].start), std::min(left[i].end, right[j].end)};
        if (overlap.start < overlap.end) {
            if (static_cast<I>(spans.size()) >= limit) return false;
            spans.push_back(overlap);
        }
        if (left[i].end <= right[j].end) ++i;
        else ++j;
    }
    return true;
}

bool subtract(Span base, const std::vector<Span>& blocks, std::vector<Span>& out, I limit) {
    double cursor = base.start;
    const std::size_t initial = out.size();
    for (Span block : blocks) {
        if (block.end <= cursor) continue;
        if (block.start >= base.end) break;
        if (block.start > cursor) {
            if (static_cast<I>(out.size() - initial) >= limit) return false;
            out.push_back({cursor, std::min(block.start, base.end)});
        }
        cursor = std::min(base.end, std::max(cursor, block.end));
        if (cursor >= base.end) break;
    }
    if (cursor < base.end) {
        if (static_cast<I>(out.size() - initial) >= limit) return false;
        out.push_back({cursor, base.end});
    }
    return true;
}

bool checked_witness(const Inputs& in, I triangle) {
    const I object = in.triangle_object[triangle];
    const I source_triangle = in.triangle_source[triangle];
    if (object < 0 || object >= in.objects || source_triangle < 0) return false;
    return !in.object_has_polygon[object] || source_triangle < in.object_triangles[object];
}

bool witness_cover(const Inputs& in, const std::vector<Candidate>& candidates, Span interval,
                   Span source, I& count) {
    count = 0;
    double cursor = interval.start;
    std::size_t position = 0;
    while (cursor < interval.end) {
        double best_end = cursor;
        I best_triangle = -1;
        while (position < candidates.size() && candidates[position].span.start <= cursor) {
            const Candidate& candidate = candidates[position++];
            // All candidate starts before this cursor have the same eligibility,
            // even where clipping many starts to interval.start changes tie order.
            const double right = std::min(interval.end, candidate.span.end);
            if (right > best_end || (right == best_end && best_triangle >= 0 &&
                                     candidate.triangle < best_triangle)) {
                best_end = right;
                best_triangle = candidate.triangle;
            }
        }
        Span mapped{};
        if (best_triangle < 0 || !checked_witness(in, best_triangle) ||
            !map_span({cursor, best_end}, source, mapped) || ++count > in.piece_limit) return false;
        cursor = best_end;
    }
    return count > 0;
}

bool edge_partition(const Inputs& in, I edge, Scratch& scratch, I* counts) {
    const double* entry = in.edges + 4 * edge;
    const Span screen{entry[0], entry[1]}, source{entry[2], entry[3]};
    if (!valid_span(screen) || screen.start >= screen.end || !valid_span(source) ||
            !(0. <= source.start && source.end <= 1.) || source.start >= source.end ||
            in.both_sides[edge] > 1) return false;
    const bool local = in.both_sides[edge] != 0;
    auto &front = scratch.front_candidates, &same = scratch.same_candidates;
    front.clear();
    same.clear();
    for (I pair = in.starts[edge]; pair < in.starts[edge + 1]; ++pair) {
        const I triangle = in.ids[pair];
        if (triangle < 0 || triangle >= in.triangles || in.front[pair] > 1) return false;
        if (in.front[pair]) {
            const Span interval{in.flo[pair], in.fhi[pair]};
            if (!valid_span(interval)) return false;
            front.push_back({interval, triangle, pair});
        }
        if (in.domains[triangle] == in.edge_domain[edge]) {
            const Span interval{in.lo[pair], in.hi[pair]};
            if (!valid_span(interval)) return false;
            same.push_back({interval, triangle, pair});
        }
    }
    order(front);
    order(same);
    const I limit = in.piece_limit;
    auto &h = scratch.strict_front, &o = scratch.same_domain;
    if (!unite(front, h, limit) || !unite(same, o, limit)) return false;
    if (!local && !intersection(h, o, scratch.object_spans, limit)) return false;
    const auto& objects = local ? h : scratch.object_spans;
    scratch.outline.clear();
    for (Span span : h) {
        if (!subtract(span, objects, scratch.outline, limit)) return false;
    }
    scratch.visible.clear();
    if (!subtract(screen, h, scratch.visible, limit)) return false;
    for (Span record : scratch.visible) {
        Span mapped{};
        if (!map_span(record, source, mapped)) return false;
    }
    counts[0] = static_cast<I>(scratch.visible.size());
    counts[1] = static_cast<I>(objects.size());
    counts[2] = static_cast<I>(scratch.outline.size());
    counts[3] = counts[4] = 0;
    scratch.hidden.clear();
    std::size_t obj = 0, outline = 0;
    while (obj < objects.size() || outline < scratch.outline.size()) {
        const bool is_object = outline >= scratch.outline.size() ||
            (obj < objects.size() && span_order(objects[obj], scratch.outline[outline]));
        const Span span = is_object ? objects[obj++] : scratch.outline[outline++];
        Span mapped{};
        I front_count = 0, same_count = 0;
        if (!map_span(span, source, mapped) || !witness_cover(in, front, span, source, front_count)) return false;
        if (is_object && !local && !witness_cover(in, same, span, source, same_count)) return false;
        counts[3] += front_count;
        counts[4] += same_count;
        if (counts[0] + counts[1] + counts[2] + counts[3] + counts[4] > limit) return false;
        scratch.hidden.push_back({mapped, static_cast<std::uint8_t>(is_object ? 1 : 2)});
    }
    return counts[0] + counts[1] + counts[2] + counts[3] + counts[4] <= limit;
}
} // namespace

extern "C" __declspec(dllexport) int compact_hidden(
        I edges, I pairs, I triangles, I objects, I piece_limit, I capacity, const I* starts, const I* ids,
        const double* lo, const double* hi, const double* flo, const double* fhi, const std::uint8_t* front,
        const double* edge_data, const std::int32_t* edge_domain, const std::uint8_t* both_sides,
        const std::int32_t* domains, const std::int32_t* triangle_object, const std::int32_t* triangle_source,
        const I* object_triangles, const std::uint8_t* object_has_polygon, I* output_offsets, I* stats,
        std::uint8_t* failed, double* output_intervals, std::uint8_t* output_categories) {
    if (edges <= 0 || edges > max_batch_edges || pairs < 0 || pairs > max_batch_pairs || triangles < 0 ||
            objects <= 0 || piece_limit <= 0 || piece_limit > max_hidden_pieces || capacity < 0 || capacity > max_hidden_pieces ||
            !valid_offsets(starts, edges, pairs) || !binary64_environment()) return 0;
    const Inputs in{starts, ids, lo, hi, flo, fhi, front, edge_data, edge_domain, both_sides,
        domains, triangle_object, triangle_source, object_triangles, object_has_polygon, triangles, objects, piece_limit};
    I total = 0;
    output_offsets[0] = 0;
    try {
        Scratch scratch;
        for (I edge = 0; edge < edges; ++edge) {
            I* counts = stats + 5 * edge;
            const bool success = edge_partition(in, edge, scratch, counts) &&
                static_cast<I>(scratch.hidden.size()) <= capacity - total;
            failed[edge] = static_cast<std::uint8_t>(!success);
            if (success) {
                for (const Record& row : scratch.hidden) {
                    output_intervals[2 * total] = row.span.start;
                    output_intervals[2 * total + 1] = row.span.end;
                    output_categories[total++] = row.category;
                }
            } else {
                std::fill(counts, counts + 5, 0);
            }
            output_offsets[edge + 1] = total;
        }
    } catch (...) {
        return 0;
    }
    return 1;
}

namespace {
constexpr I batch_limit = 128;
constexpr I output_target = 250'000;

struct Rectangle {
    I x0, x1, y0, y1;
    bool operator==(const Rectangle& b) const {
        return x0 == b.x0 && x1 == b.x1 && y0 == b.y0 && y1 == b.y1;
    }
};

struct Hash {
    std::size_t operator()(const Rectangle& key) const {
        std::uint64_t value = 0x243f6a8885a308d3;
        for (I coordinate : {key.x0, key.x1, key.y0, key.y1}) {
            value ^= std::uint64_t(coordinate) + 0x9e3779b97f4a7c15 + (value << 6) + (value >> 2);
        }
        return static_cast<std::size_t>(value);
    }
};


// std::list entries are stable. A page borrows array *elements*, never
// container or iterator state. All FIFO eviction stays with the producer.
struct ScanBF {
    const I* ids;
    I count, first, second;
    double x0,y0,x1,y1;
};
struct DispatchBF {
    const I* support;
    const double* bounds;
    I seq;
    unsigned control;
    ScanBF queries[128];
    I count=0,scanned=0,raw=0;
    bool complete=false;
};
struct OwnerBF {
    DispatchBF* active=nullptr;
    I completed=0;
    std::function<bool(I)> retire;
};

struct Entry {
    Rectangle key;
    std::vector<I> triangles;
    I until_bf=0;
};

struct Grid {
    I nx, ny, items_count, triangles, entry_limit, byte_limit;
    double xmin, ymin, cell_width;
    const I *starts, *items, *support;
    const double* bounds;
    I bytes = 0, peak_bytes = 0, peak_entries = 0;
    std::list<Entry> fifo;
    std::unordered_map<Rectangle, std::list<Entry>::iterator, Hash> cache;
    std::vector<I> filtered, raw;
    std::vector<std::uint64_t> marks;
    OwnerBF* bf=nullptr;
};

I cell(double value, double start, double width, I last) {
    const double coordinate = std::floor((value-start)/width);
    if (coordinate < 0.) return 0;
    if (coordinate > static_cast<double>(last)) return last;
    if (!std::isfinite(coordinate)) return -1;
    return static_cast<I>(coordinate);
}

bool support_match(const I* vertices, I first, I second) {
    return (vertices[0] == first || vertices[1] == first || vertices[2] == first)
        && (vertices[0] == second || vertices[1] == second || vertices[2] == second);
}

bool fp_environment() {
    return std::fegetround() == FE_TONEAREST && !(_mm_getcsr() & 0xe040);
}


// Three levels of 64-bit words, scoped to one query context.
// The validated grid has 0 <= items[i] < triangles. A set bit corresponds
// to precisely the same triangle index as sort/unique on the gathered cells.
// No coordinates are quantized and the order of emitted IDs stays ascending.
using Mask = std::uint64_t;
static unsigned take_low(Mask& bits) noexcept {
    unsigned long slot;
    _BitScanForward64(&slot,bits);
    bits &= bits-1;
    return slot;
}

bool exact_union(Grid& grid, Rectangle key, std::vector<I>& output) {
    const auto n = grid.triangles;
    if (n<=0 || n>1048576 || grid.byte_limit<65536) return false;
    I total=0;
    for (I y=key.y0;y<=key.y1;++y) {
        total+=grid.starts[y*grid.nx+key.x1+1]-grid.starts[y*grid.nx+key.x0];
    }
    // Tiny lists pay less for a plain sort. Do not retain a large scratch
    // array for very sparse or oversized inputs.
    if (total<96) return false;
    const auto a=(n+63)/64, b=(a+63)/64, c=(b+63)/64;
    if ((a+b+c)*8>grid.byte_limit/4) return false;
    // Reserve before marking anything. A failed allocation leaves no stale
    // membership for the caller's retry. Largest scratch is under 131 KiB.
    if (grid.marks.empty()) {
        try { grid.marks.resize(a+b+c,0); }
        catch (const std::bad_alloc&) { return false; }
    }
    if (output.capacity()<static_cast<std::size_t>(std::min(total,n)))
        output.reserve(std::min(total,n));
    Mask* leaves=grid.marks.data();
    Mask* middle=leaves+a;
    Mask* roots=middle+b;
    for (I y=key.y0;y<=key.y1;++y) {
        const I first=grid.starts[y*grid.nx+key.x0], last=grid.starts[y*grid.nx+key.x1+1];
        for (I pos=first;pos<last;++pos) {
            const auto id=static_cast<Mask>(grid.items[pos]);
            const auto word=id>>6, group=word>>6;
            leaves[word]|=Mask{1}<<(id&63);
            middle[group]|=Mask{1}<<(word&63);
            roots[group>>6]|=Mask{1}<<(group&63);
        }
    }
    for (I r=0;r<c;++r) {
        Mask top=roots[r]; roots[r]=0;
        while (top) {
            const auto group=(r<<6)+take_low(top);
            Mask row=middle[group]; middle[group]=0;
            while (row) {
                const auto word=(group<<6)+take_low(row);
                Mask leaf=leaves[word]; leaves[word]=0;
                while (leaf) output.push_back((word<<6)+take_low(leaf));
            }
        }
    }
    return true;
}

void gather(Grid& grid, Rectangle key, std::vector<I>& output) {
    if (exact_union(grid,key,output)) return;
    for (I y = key.y0; y <= key.y1; ++y) {
        const I first = grid.starts[y*grid.nx+key.x0], last = grid.starts[y*grid.nx+key.x1+1];
        if (first < last) output.insert(output.end(), grid.items+first, grid.items+last);
    }
    std::sort(output.begin(), output.end());
    auto unique = std::unique(output.begin(), output.end());
    output.erase(unique, output.end());
}

void remember(Grid& grid, Rectangle key, const std::vector<I>& bucket) {
    const I size = static_cast<I>(bucket.size()) * static_cast<I>(sizeof(I));
    if (size > grid.byte_limit) return;
    grid.fifo.push_back({key, bucket});
    try {
        grid.cache.emplace(key, std::prev(grid.fifo.end()));
    } catch (...) {
        grid.fifo.pop_back();
        throw;
    }
    grid.bytes += size;
    while (grid.bytes > grid.byte_limit || static_cast<I>(grid.fifo.size()) > grid.entry_limit) {
        const Entry& oldest = grid.fifo.front();
        grid.bytes -= static_cast<I>(oldest.triangles.size()) * static_cast<I>(sizeof(I));
        grid.cache.erase(oldest.key);
        grid.fifo.pop_front();
    }
    grid.peak_bytes = std::max(grid.peak_bytes, grid.bytes);
    grid.peak_entries = std::max(grid.peak_entries, static_cast<I>(grid.fifo.size()));
}
} // namespace

extern "C" __declspec(dllexport) void* grid_create(
        I nx, I ny, I items_count, I triangles, I entry_limit, I byte_limit,
        double xmin, double ymin, double cell_width, const I* starts, const I* items,
        const I* support, const double* bounds) {
    if (nx <= 0 || ny <= 0 || nx > 20'000'000 / ny || items_count < 0 || items_count > 20'000'000 ||
            triangles < 0 || triangles > std::numeric_limits<I>::max() / 8 ||
            entry_limit <= 0 || entry_limit > 4096 || byte_limit < 0 || byte_limit > 32 * 1024 * 1024 ||
            !std::isfinite(xmin) || !std::isfinite(ymin) || !(std::isfinite(cell_width) && cell_width > 0.) ||
            !fp_environment() || starts[0] != 0 || starts[nx*ny] != items_count) return nullptr;
    for (I i = 0; i < nx*ny; ++i) {
        if (starts[i] > starts[i+1]) return nullptr;
    }
    for (I i = 0; i < items_count; ++i) {
        if (items[i] < 0 || items[i] >= triangles) return nullptr;
    }
    try {
        return new Grid{nx, ny, items_count, triangles, entry_limit, byte_limit, xmin, ymin, cell_width,
                        starts, items, support, bounds, 0, 0, 0, {}, {}, {}, {}};
    } catch (...) {
        return nullptr;
    }
}

extern "C" __declspec(dllexport) void grid_close(void* context) {
    delete static_cast<Grid*>(context);
}

// status: 0 processed all, 1 reached output target, 2 original pair
// budget exceeded on final returned row, 3 replay unprocessed suffix.
extern "C" __declspec(dllexport) I grid_query(
        void* context, I rows, const double* edges, const I* vertices, I max_remaining, I capture_raw,
        I* filtered_offsets, I* raw_offsets, I* metrics, I* status) {
    Grid& grid = *static_cast<Grid*>(context);
    grid.filtered.clear();
    grid.raw.clear();
    filtered_offsets[0] = raw_offsets[0] = 0;
    *status = 3;
    if (rows <= 0 || rows > batch_limit || max_remaining < 0 || !fp_environment()) return 0;
    I processed = 0;
    try {
        std::vector<I> gathered, raw, admitted;
        for (I i = 0; i < rows; ++i) {
            const double* xy = edges + 4*i;
            if (!std::all_of(xy, xy+4, [](double n) { return std::isfinite(n) && std::fabs(n) <= 1.0e15; })) {
                return processed;
            }
            // NumPy selects the second operand on equal signed zeros.
            const double low_x = std::nextafter(xy[0] < xy[2] ? xy[0] : xy[2], -INFINITY);
            const double low_y = std::nextafter(xy[1] < xy[3] ? xy[1] : xy[3], -INFINITY);
            const double high_x = std::nextafter(xy[0] > xy[2] ? xy[0] : xy[2], INFINITY);
            const double high_y = std::nextafter(xy[1] > xy[3] ? xy[1] : xy[3], INFINITY);
            const Rectangle key{cell(low_x, grid.xmin, grid.cell_width, grid.nx-1),
                                cell(high_x, grid.xmin, grid.cell_width, grid.nx-1),
                                cell(low_y, grid.ymin, grid.cell_width, grid.ny-1),
                                cell(high_y, grid.ymin, grid.cell_width, grid.ny-1)};
            if (key.x0 < 0 || key.y0 < 0 || key.x1 < key.x0 || key.y1 < key.y0) return processed;
            const auto found = grid.cache.find(key);
            const bool hit = found != grid.cache.end();
            gathered.clear();
            if (!hit) gather(grid, key, gathered);
            const auto& bucket = hit ? found->second->triangles : gathered;
            if (grid.bf) {
                if (capture_raw || !grid.bf->active || bucket.size()>static_cast<size_t>(grid.byte_limit/8))
                    return processed;
                if (!hit) {
                    // Drain first, BEFORE making a new cached copy. The serial
                    // reference inserts then evicts; our accepted prefix is identical.
                    const I extra=static_cast<I>(bucket.size())*8;
                    while (grid.bytes+extra>grid.byte_limit ||
                           static_cast<I>(grid.fifo.size())>=grid.entry_limit) {
                        const Entry& victim=grid.fifo.front();
                        if (victim.until_bf>grid.bf->completed && !grid.bf->retire(victim.until_bf)) return processed;
                        grid.bytes-=static_cast<I>(victim.triangles.size())*8;
                        grid.cache.erase(victim.key);
                        grid.fifo.pop_front();
                    }
                    remember(grid,key,bucket);
                }
                // byte_limit and entry_limit guarantee the newest entry survives.
                auto& entry=hit? *found->second : grid.fifo.back();
                auto& batch=*grid.bf->active;
                entry.until_bf=batch.seq;
                batch.queries[i]={entry.triangles.data(),static_cast<I>(entry.triangles.size()),
                                  vertices[2*i],vertices[2*i+1],low_x,low_y,high_x,high_y};
                metrics[4*i+1]=static_cast<I>(hit);
                metrics[4*i+2]=grid.peak_bytes;
                metrics[4*i+3]=grid.peak_entries;
                batch.count=i+1;
                ++processed;
                continue;
            }

            raw.clear();
            admitted.clear();
            I raw_count = 0;
            const auto limit_lo=_mm_set_pd(low_y,low_x);
            const auto limit_hi=_mm_set_pd(high_y,high_x);
            for (I triangle : bucket) {
                const double* b = grid.bounds+4*triangle;
                const auto in0=_mm_cmple_pd(_mm_loadu_pd(b),limit_hi);
                const auto in1=_mm_cmple_pd(limit_lo,_mm_loadu_pd(b+2));
                if (_mm_movemask_pd(_mm_and_pd(in0,in1))!=3) continue;
                ++raw_count;
                if (capture_raw) raw.push_back(triangle);
                if (raw_count <= max_remaining &&
                        !support_match(grid.support+3*triangle, vertices[2*i], vertices[2*i+1])) {
                    admitted.push_back(triangle);
                }
            }
            const bool limit_failure = raw_count > max_remaining;
            if (processed && (grid.filtered.size()+admitted.size() > output_target ||
                              grid.raw.size()+raw.size() > output_target)) {
                *status = 1;
                return processed;
            }
            // Complete all allocations before changing the FIFO or publishing offsets.
            if (!limit_failure && grid.filtered.capacity() - grid.filtered.size() < admitted.size()) {
                grid.filtered.reserve(std::max(grid.filtered.size()+admitted.size(), grid.filtered.capacity()*2));
            }
            if (grid.raw.capacity()-grid.raw.size() < raw.size()) {
                grid.raw.reserve(std::max(grid.raw.size()+raw.size(), grid.raw.capacity()*2));
            }
            if (!hit) remember(grid, key, bucket);
            if (!limit_failure) grid.filtered.insert(grid.filtered.end(), admitted.begin(), admitted.end());
            grid.raw.insert(grid.raw.end(), raw.begin(), raw.end());
            filtered_offsets[i+1] = static_cast<I>(grid.filtered.size());
            raw_offsets[i+1] = static_cast<I>(grid.raw.size());
            metrics[4*i] = raw_count;
            metrics[4*i+1] = static_cast<I>(hit);
            metrics[4*i+2] = grid.peak_bytes;
            metrics[4*i+3] = grid.peak_entries;
            ++processed;
            if (limit_failure) {
                *status = 2;
                return processed;
            }
            max_remaining -= raw_count;
        }
    } catch (...) {
        return processed;
    }
    *status = 0;
    return processed;
}

extern "C" __declspec(dllexport) const I* grid_results(void* context, I raw) {
    auto& grid = *static_cast<Grid*>(context);
    return raw ? grid.raw.data() : grid.filtered.data();
}

extern "C" __declspec(dllexport) const I* grid_cache_entry(void* context, I n, I* key_and_count) {
    auto& grid = *static_cast<Grid*>(context);
    if (n < 0 || n >= static_cast<I>(grid.fifo.size())) {
        key_and_count[4] = -1;
        return nullptr;
    }
    auto entry = std::next(grid.fifo.begin(), n);
    key_and_count[0] = entry->key.x0;
    key_and_count[1] = entry->key.x1;
    key_and_count[2] = entry->key.y0;
    key_and_count[3] = entry->key.y1;
    key_and_count[4] = static_cast<I>(entry->triangles.size());
    return entry->triangles.data();
}

// For a visible source interval the active back surfaces are affine depth
// graphs. Between consecutive support endpoints it suffices to certify one
// winner at both ends. Interior crossings or uncertain comparisons replay
// the original rational envelope; no computed crossing is rounded here.
namespace {
struct BackSurface {
    Span span;
    double intercept, slope;
    std::int32_t domain;
};

bool strictly_lower(const BackSurface& a, const BackSurface& b, double u) {
    if (a.intercept < b.intercept && a.slope <= b.slope) return true;
    if (u > 0.0 && a.intercept <= b.intercept && a.slope < b.slope) return true;
    if (u == 0.0) return a.intercept < b.intercept;
    const double left = a.slope * u, right = b.slope * u;
    const double d = (a.intercept + left) - (b.intercept + right);
    const double scale = std::abs(a.intercept)+std::abs(b.intercept)+std::abs(left)+std::abs(right);
    const double bound = 64.0 * epsilon * scale + 32.0 * std::numeric_limits<double>::denorm_min();
    return std::isfinite(d) && std::isfinite(bound) && d < -bound;
}

bool nearest_category(const std::vector<BackSurface>& surfaces, double left, double right,
                      std::int32_t source, std::uint8_t& category) {
    const double mid = left + (right-left)*0.5;
    const BackSurface* winner = nullptr;
    double best = infinity;
    for (const auto& face : surfaces) {
        if (face.span.end <= left || face.span.start >= right) continue;
        const double depth = face.intercept + face.slope * mid;
        if (!std::isfinite(depth)) return false;
        if (!winner || depth < best) { best = depth; winner = &face; }
    }
    category = 0;
    if (!winner) return true;
    for (const auto& face : surfaces) {
        if (&face == winner || face.span.end <= left || face.span.start >= right) continue;
        if (face.intercept == winner->intercept && face.slope == winner->slope) {
            if (face.domain != winner->domain) return false;
        } else if (!strictly_lower(*winner, face, left) || !strictly_lower(*winner, face, right)) {
            return false;
        }
    }
    category = static_cast<std::uint8_t>(winner->domain == source);
    return true;
}
}

extern "C" __declspec(dllexport) int certify_visible_domains(
    I edges, I pairs, I visible_count, I limit, I capacity,
    const I* starts, const I* vis_offsets, const double* visible, const std::uint8_t* failed_back,
    const double* lo, const double* hi, const std::uint8_t* back, const double* g0, const double* g1,
    const std::int32_t* domains, const std::int32_t* source, const std::uint8_t* local,
    I* offsets, I* single_counts, std::uint8_t* certified, double* spans, std::uint8_t* categories) {
    if (edges <= 0 || edges > max_batch_edges || pairs < 0 || pairs > max_batch_pairs ||
        visible_count < 0 || visible_count > pairs+edges || limit <= 0 || capacity < 0 ||
        !valid_offsets(starts, edges, pairs) || !valid_offsets(vis_offsets, edges, visible_count) ||
        !binary64_environment()) return 0;
    try {
        std::vector<BackSurface> surfaces;
        std::vector<double> cuts;
        I used = 0;
        offsets[0] = 0;
        for (I e=0; e<edges; ++e) {
            I write = used, single = 0;
            bool ok = !failed_back[e] && !local[e] && starts[e+1]-starts[e] <= 128;
            for (I v=vis_offsets[e]; ok && v<vis_offsets[e+1]; ++v) {
                const double start = visible[2*v], end = visible[2*v+1];
                if (!(start >= 0.0 && start < end && end <= 1.0)) { ok = false; break; }
                surfaces.clear(); cuts.clear();
                cuts.push_back(start); cuts.push_back(end);
                bool one_domain = true;
                for (I i=starts[e]; i<starts[e+1]; ++i) {
                    if (!back[i] || hi[i] <= start || lo[i] >= end) continue;
                    const double a = std::max(start,lo[i]), b = std::min(end,hi[i]);
                    const double slope = g1[i]-g0[i];
                    if (!(a < b && std::isfinite(g0[i]) && std::isfinite(slope))) { ok = false; break; }
                    if (!surfaces.empty() && surfaces.front().domain != domains[i]) one_domain = false;
                    surfaces.push_back({{a,b},g0[i],slope,domains[i]});
                    cuts.push_back(a); cuts.push_back(b);
                }
                if (!ok) break;
                const I n = static_cast<I>(surfaces.size());
                // Every intermediate envelope uses a subset of these lines.
                // Count all possible distinct pair crossings and endpoints so
                // bypassing its divide-and-conquer cannot bypass its budget.
                if (2*n + n*(n-1)/2 + 1 > limit) { ok = false; break; }
                if (one_domain && n) ++single;
                std::sort(cuts.begin(),cuts.end());
                cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
                for (size_t j=1; j<cuts.size(); ++j) {
                    const double a=cuts[j-1], b=cuts[j];
                    std::uint8_t category=0;
                    if (one_domain) {
                        if (n && surfaces.front().domain == source[e]) {
                            for (const auto& surface : surfaces) {
                                if (surface.span.end > a && surface.span.start < b) { category=1; break; }
                            }
                        }
                    } else if (!nearest_category(surfaces,a,b,source[e],category)) { ok=false; break; }
                    if (write > used && spans[2*write-1] == a && categories[write-1] == category) {
                        spans[2*write-1] = b;
                    } else {
                        if (write == capacity) { ok=false; break; }
                        spans[2*write]=a; spans[2*write+1]=b; categories[write]=category; ++write;
                    }
                }
            }
            if (ok) used = write;
            offsets[e+1] = used; single_counts[e] = ok ? single : 0;
            certified[e] = static_cast<std::uint8_t>(ok);
        }
        return 1;
    } catch (...) { return 0; }
}

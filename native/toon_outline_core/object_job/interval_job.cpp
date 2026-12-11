// SPDX-License-Identifier: GPL-3.0-or-later
// Build in place of the frozen native_intervals.cpp translation unit.
#include "../legacy/native_intervals.cpp"

namespace {
struct IntervalInput {
    const I* starts;
    const double* front_lo;
    const double* front_hi;
    const std::uint8_t* front;
    const double* intervals;
    const double* lo;
    const double* hi;
    const double* g0;
    const double* g1;
    const std::int32_t* domains;
    const std::int32_t* source;
    const std::uint8_t* local;
    I edges;
    I pairs;
    I limit;
};

struct IntervalOutput {
    I* blocked_offsets;
    I* visible_offsets;
    I* category_offsets;
    I* single_counts;
    double* blocked;
    double* visible;
    double* back_lo;
    double* back_hi;
    double* category_spans;
    std::uint8_t* failed;
    std::uint8_t* back;
    std::uint8_t* failed_back;
    std::uint8_t* certified;
    std::uint8_t* categories;
    I category_capacity;
    I certified_count;
    I unresolved_count;
    I crossings;
};

struct RootWindow {
    double lo;
    double hi;
    double value;
};

bool same_depth(const BackSurface& a, const BackSurface& b) noexcept {
    return a.intercept == b.intercept && a.slope == b.slope;
}

class Envelope {
public:
    std::vector<BackSurface> faces;
    std::vector<double> cuts;
    std::vector<RootWindow> roots;

    const BackSurface* pick(double left, double right, double at) const noexcept {
        const BackSurface* selected = nullptr;
        double best = infinity;
        for (const auto& face : faces) {
            if (face.span.start >= right || face.span.end <= left) continue;
            const auto z = face.intercept + face.slope * at;
            if (z < best) { best = z; selected = &face; }
        }
        return selected;
    }

    bool certain(const BackSurface& winner, double left, double right, double at, bool span) const noexcept {
        for (const auto& face : faces) {
            if (face.domain == winner.domain || face.span.start >= right || face.span.end <= left) continue;
            if (span) {
                if (!strictly_lower(winner, face, left) || !strictly_lower(winner, face, right)) return false;
            } else if (!strictly_lower(winner, face, at)) return false;
        }
        return true;
    }

    bool gather_roots(double first, double last) noexcept {
        roots.clear();
        for (std::size_t a = 0; a < faces.size(); ++a) {
            const auto& left = faces[a];
            if (left.span.start >= last || left.span.end <= first) continue;
            for (std::size_t b = a+1; b < faces.size(); ++b) {
                const auto& right = faces[b];
                if (left.domain == right.domain || right.span.start >= last || right.span.end <= first) continue;
                if (same_depth(left, right)) continue;
                if ((strictly_lower(left, right, first) && strictly_lower(left, right, last))
                        || (strictly_lower(right, left, first) && strictly_lower(right, left, last))) continue;
                const auto numerator = right.intercept-left.intercept;
                const auto denominator = left.slope-right.slope;
                // An exact affine crossing is bounded by the rounded quotient
                // of two binary64 subtractions. Each normal operation has a
                // relative error below one ulp. Refuse collapsed, underflowed
                // or coincident events rather than changing a small span.
                if (!std::isnormal(numerator) || !std::isnormal(denominator)) return false;
                const auto root = numerator/denominator;
                if (!std::isnormal(root) || !(root > first && root < last)) return false;
                const auto delta = 16.*epsilon*std::abs(root);
                const auto lo = std::nextafter(root-delta, -infinity);
                const auto hi = std::nextafter(root+delta, infinity);
                if (!(first < lo && lo < hi && hi < last) || roots.size() >= 256) return false;
                roots.push_back({lo, hi, root});
            }
        }
        std::sort(roots.begin(), roots.end(), [](const auto& a, const auto& b) { return a.lo < b.lo; });
        double previous = first;
        for (const auto& entry : roots) {
            if (!(previous < entry.lo)) return false;
            previous = entry.hi;
        }
        return true;
    }

    bool emit(IntervalOutput& out, I base, I& written, double first, double last, std::uint8_t cat) const noexcept {
        if (!(first < last)) return false;
        if (written > base && out.category_spans[2*written-1] == first && out.categories[written-1] == cat) {
            out.category_spans[2*written-1] = last;
        } else {
            if (written == out.category_capacity) return false;
            out.category_spans[2*written] = first;
            out.category_spans[2*written+1] = last;
            out.categories[written++] = cat;
        }
        return true;
    }

    bool slab(IntervalOutput& out, I base, I& written, double left, double right,
              std::int32_t source, I& crossings) {
        const double midpoint = left+(right-left)*.5;
        const auto* winner = pick(left, right, midpoint);
        if (!winner || certain(*winner, left, right, midpoint, true)) {
            return emit(out, base, written, left, right, winner && winner->domain == source);
        }
        if (!gather_roots(left, right) || roots.empty()) return false;
        double real_start = left, output_start = left;
        I changes = 0;
        for (std::size_t i = 0; i <= roots.size(); ++i) {
            const auto real_stop = i < roots.size() ? roots[i].lo : right;
            const auto output_stop = i < roots.size() ? roots[i].value : right;
            const auto center = real_start+(real_stop-real_start)*.5;
            if (!(real_start < center && center < real_stop)) return false;
            const auto* selected = pick(left, right, center);
            if (!selected || !certain(*selected, left, right, center, false)) return false;
            const bool category = selected->domain == source;
            if (!emit(out, base, written, output_start, output_stop, category)) return false;
            output_start = output_stop;
            if (i < roots.size()) { real_start = roots[i].hi; ++changes; }
        }
        crossings += changes;
        return true;
    }

    bool window(const IntervalInput& in, IntervalOutput& out, I row, I base, I& written, I visible,
                I& single, I& crossings) {
        const auto start = out.visible[2*visible];
        const auto end = out.visible[2*visible+1];
        if (!(start >= 0. && end <= 1. && start < end)) return false;
        faces.clear(); cuts.clear();
        cuts.push_back(start); cuts.push_back(end);
        bool one_domain = true;
        for (I i = in.starts[row]; i < in.starts[row+1]; ++i) {
            if (!out.back[i] || out.back_hi[i] <= start || out.back_lo[i] >= end) continue;
            const double a = std::max(start, out.back_lo[i]), b = std::min(end, out.back_hi[i]);
            const double slope = in.g1[i]-in.g0[i];
            if (!(a < b && std::abs(in.g0[i]) <= 1.e100 && std::abs(slope) <= 1.e100)) return false;
            if (!faces.empty() && faces.front().domain != in.domains[i]) one_domain = false;
            faces.push_back({{a,b},in.g0[i],slope,in.domains[i]});
            cuts.push_back(a); cuts.push_back(b);
        }
        const auto n = static_cast<I>(faces.size());
        if (2*n + n*(n-1)/2 + 1 > in.limit) return false;
        if (one_domain && n) ++single;
        std::sort(cuts.begin(), cuts.end());
        cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
        for (std::size_t i = 1; i < cuts.size(); ++i) {
            const auto a = cuts[i-1], b = cuts[i];
            if (one_domain) {
                bool match = false;
                if (n && faces.front().domain == in.source[row]) {
                    for (const auto& face : faces) {
                        if (face.span.end > a && face.span.start < b) { match = true; break; }
                    }
                }
                if (!emit(out, base, written, a, b, match)) return false;
            } else if (!slab(out, base, written, a, b, in.source[row], crossings)) return false;
        }
        return true;
    }
};
}

extern "C" __declspec(dllexport) std::uint32_t toon_object_interval_job_abi() noexcept { return 1; }

extern "C" __declspec(dllexport) int toon_object_interval_job(const IntervalInput* in, IntervalOutput* out) noexcept {
    if (!in || !out || in->edges <= 0 || in->edges > max_batch_edges || in->pairs < 0 || in->pairs > max_batch_pairs
            || out->category_capacity < 0) return 0;
    try {
        const auto count = in->edges, pairs = in->pairs;
        if (!merge_edges(count, pairs, in->starts, in->front_lo, in->front_hi, in->front, in->intervals,
                         in->limit, pairs, pairs+count, out->blocked_offsets, out->visible_offsets,
                         out->blocked, out->visible, out->failed)) return 0;
        if (!clip_back_edges(count, pairs, out->visible_offsets[count], in->starts, out->visible_offsets, out->failed,
                             in->lo, in->hi, in->g0, in->g1, out->back_lo, out->back_hi, out->back,
                             out->failed_back)) return 0;
        Envelope envelope;
        // Reuse all temporary buffers across the source batch.
        envelope.faces.reserve(160); envelope.cuts.reserve(322); envelope.roots.reserve(256);
        I committed = 0;
        out->category_offsets[0] = 0;
        out->certified_count = out->unresolved_count = out->crossings = 0;
        for (I row = 0; row < count; ++row) {
            I next = committed, single = 0, crossings = 0;
            const auto candidates = in->starts[row+1]-in->starts[row];
            bool ok = !out->failed[row] && (!out->failed_back[row] || !candidates)
                && !in->local[row] && candidates <= 160;
            for (I v = out->visible_offsets[row]; ok && v < out->visible_offsets[row+1]; ++v) {
                ok = envelope.window(*in, *out, row, committed, next, v, single, crossings);
            }
            out->certified[row] = static_cast<std::uint8_t>(ok);
            out->single_counts[row] = ok ? single : 0;
            if (ok) {
                committed = next;
                ++out->certified_count;
                out->crossings += crossings;
            } else if (candidates && !in->local[row] && out->visible_offsets[row+1] > out->visible_offsets[row]) {
                ++out->unresolved_count;
            }
            out->category_offsets[row+1] = committed;
        }
        return 1;
    } catch (...) { return 0; }
}

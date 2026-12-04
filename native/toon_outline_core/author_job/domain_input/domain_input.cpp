// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#pragma float_control(precise, on, push)

namespace {
using I = std::int32_t;
using U = std::uint64_t;
using Cancel = std::atomic<bool>;
constexpr I max_sources = 100000;
constexpr U sign = U{1} << 63;
constexpr U fraction_mask = (U{1} << 52) - 1;
constexpr auto powers = [] {
    std::array<U, 20> result{};
    result[0] = 1;
    for (std::size_t i = 1; i < result.size(); ++i) result[i] = 10 * result[i-1];
    return result;
}();

struct Chunk {
    const void* endpoints;
    const double *xy, *w;
    I start, count;
};

struct Output {
    I *rows, *codes, *ranks;
    double *xy, *w, *chord;
    void* vertices;
    I capacity, vertex_count;
    double chord_sum;
};

enum Status : I { ok, cancelled, bad_input, bad_world, bad_projection, projection_conflict,
                  bad_chord, bad_sum, out_of_memory, tiny_chord };
struct StopSort {};

bool stopped(const Cancel* cancel) noexcept {
    return cancel && cancel->load(std::memory_order_relaxed);
}

struct Digits {
    U padded;
    unsigned count;
};

Digits decimal(U value, unsigned limit) noexcept {
    unsigned count = 1;
    while (count < limit && value >= powers[count]) ++count;
    return {value * powers[limit-count], count};
}

bool less(Digits a, Digits b) noexcept {
    return a.padded != b.padded ? a.padded < b.padded : a.count < b.count;
}

struct Vertex {
    std::int64_t id;
    Digits key;

    explicit Vertex(std::int64_t value) noexcept
        : id(value), key(decimal(value < 0 ? U{0}-static_cast<U>(value) : static_cast<U>(value), 19)) {}
};

bool before(const Vertex& a, const Vertex& b) noexcept {
    if ((a.id < 0) != (b.id < 0)) return a.id < 0;
    return less(a.key, b.key);
}

using World = std::array<U, 3>;

U exponent(U value) noexcept { return (value >> 52) & 0x7ff; }

U hex_significand(U value) noexcept {
    const U fraction = value & fraction_mask;
    const U sign_order = value & sign ? 0 : U{1} << 55;
    if (exponent(value)) return sign_order + (U{1} << 53) + 2*fraction;
    // In float.hex(), zero has a single fraction digit. 'p' sorts after all
    // hex digits, so zero sits between subnormals starting with 0 and 1.
    return sign_order + (fraction ? 2*fraction : (U{1} << 49)-1);
}

bool hex_before(U a, U b) noexcept {
    const U first = hex_significand(a), second = hex_significand(b);
    if (first != second) return first < second;
    const int x = static_cast<int>(exponent(a)) - 1023;
    const int y = static_cast<int>(exponent(b)) - 1023;
    if ((x < 0) != (y < 0)) return y < 0; // '+' precedes '-'.
    return less(decimal(x < 0 ? -x : x, 4), decimal(y < 0 ? -y : y, 4));
}

bool before(const World& a, const World& b) noexcept {
    for (unsigned axis = 0; axis < 3; ++axis) {
        if (a[axis] != b[axis]) return hex_before(a[axis], b[axis]);
    }
    return false;
}

// Error-compensated norm with exponent scaling. Subnormal chords use the
// reference path to avoid double rounding across the final exponent shift.
double chord_length(double x, double y) noexcept {
    x = std::abs(x);
    y = std::abs(y);
    if (x < y) std::swap(x, y);
    if (!y) return x;
    int exp = 0;
    x = std::frexp(x, &exp);
    y = std::ldexp(y, -exp);
    const double xx = x*x, yy = y*y, head = xx+yy;
    const double tail = (xx-head+yy) + (std::fma(x,x,-xx) + std::fma(y,y,-yy));
    const double root = std::sqrt(head);
    return std::ldexp(root + (std::fma(-root,root,head)+tail)/(2*root), exp);
}

class ChordSum {
public:
    bool add(double value) noexcept {
        std::size_t keep = 0;
        for (std::size_t i = 0; i < count_; ++i) {
            double part = partials_[i];
            if (std::abs(value) < std::abs(part)) std::swap(value, part);
            const double head = value + part;
            const double tail = part - (head - value);
            if (tail != 0.) partials_[keep++] = tail;
            value = head;
        }
        if (!std::isfinite(value) || keep == partials_.size()) return false;
        count_ = keep;
        if (value) partials_[count_++] = value;
        return true;
    }

    double total() const noexcept {
        auto count = count_;
        if (!count) return 0.;
        double head = partials_[--count];
        double tail = 0.;
        while (count) {
            const double value = head, part = partials_[--count];
            head = value + part;
            tail = part - (head - value);
            if (tail) break;
        }
        if (count && ((tail < 0. && partials_[count-1] < 0.) || (tail > 0. && partials_[count-1] > 0.))) {
            const double twice = 2*tail;
            const double rounded = head + twice;
            if (rounded-head == twice) head = rounded;
        }
        return head;
    }

private:
    std::array<double, 128> partials_{};
    std::size_t count_ = 0;
};

template<typename Key, typename Save, typename Same>
I assign(std::vector<Key>& keys, Output& out, const Cancel* cancel, Save save, Same same) {
    std::vector<I> order(keys.size());
    std::iota(order.begin(), order.end(), 0);
    unsigned comparisons = 0;
    std::sort(order.begin(), order.end(), [&](I a, I b) {
        if ((++comparisons & 4095u) == 0 && stopped(cancel)) throw StopSort{};
        return before(keys[a], keys[b]);
    });
    I rank = -1, representative = order.front();
    for (std::size_t i = 0; i < order.size(); ++i) {
        if ((i & 4095u) == 0 && stopped(cancel)) return cancelled;
        const I row = order[i];
        if (!i || !same(keys[row], keys[representative])) {
            representative = row;
            save(++rank, keys[row]);
        } else if (out.xy[2*row] != out.xy[2*representative] || out.xy[2*row+1] != out.xy[2*representative+1]
                    || out.w[row] != out.w[representative]) {
            return projection_conflict;
        }
        out.codes[row] = rank;
    }
    out.vertex_count = rank+1;
    return ok;
}

I assemble(const Chunk* chunks, I count, bool welded, Output& out, const Cancel* cancel) {
    std::vector<World> positions;
    std::vector<Vertex> vertices;
    if (welded) positions.reserve(2*out.capacity);
    else vertices.reserve(2*out.capacity);
    ChordSum sum;
    I source = 0;
    for (I chunk_id = 0; chunk_id < count; ++chunk_id) {
        const auto& chunk = chunks[chunk_id];
        if (chunk.count <= 0 || chunk.count > out.capacity-source || chunk.start < 0
                || chunk.count-1 > std::numeric_limits<I>::max()-chunk.start
                || !chunk.xy || !chunk.w || !chunk.endpoints) return bad_input;
        for (I i = 0; i < chunk.count; ++i, ++source) {
            if (!(source & 1023) && stopped(cancel)) return cancelled;
            out.rows[source] = chunk.start+i;
            out.ranks[source] = source;
            for (I end = 0; end < 2; ++end) {
                const I from = 2*i+end, to = 2*source+end;
                const double* point = chunk.xy + 2*from;
                const double w = chunk.w[from];
                if (!std::isfinite(point[0]) || !std::isfinite(point[1]) || !std::isfinite(w) || !(w > 0.)) {
                    return bad_projection;
                }
                out.xy[2*to] = point[0];
                out.xy[2*to+1] = point[1];
                out.w[to] = w;
                if (welded) {
                    World position{};
                    std::memcpy(position.data(), static_cast<const double*>(chunk.endpoints)+3*from, sizeof position);
                    for (U axis : position) if (exponent(axis) == 0x7ff) return bad_world;
                    positions.push_back(position);
                } else {
                    vertices.emplace_back(static_cast<const std::int64_t*>(chunk.endpoints)[from]);
                }
            }
        }
    }
    if (source != out.capacity) return bad_input;
    I status;
    if (welded) {
        status = assign(positions, out, cancel, [&](I rank, const World& key) {
            std::memcpy(static_cast<double*>(out.vertices)+3*rank, key.data(), sizeof key);
        }, [](const World& a, const World& b) { return a == b; });
    } else {
        status = assign(vertices, out, cancel, [&](I rank, const Vertex& key) {
            static_cast<std::int64_t*>(out.vertices)[rank] = key.id;
        }, [](const Vertex& a, const Vertex& b) { return a.id == b.id; });
    }
    if (status) return status;
    for (I i = 0; i < source; ++i) {
        if (!(i & 1023) && stopped(cancel)) return cancelled;
        const double* xy = out.xy+4*i;
        const double x = xy[2]-xy[0], y = xy[3]-xy[1];
        if (!std::isfinite(x) || !std::isfinite(y)) return bad_chord;
        const double chord = chord_length(x,y);
        if (!std::isfinite(chord)) return bad_chord;
        if (std::fpclassify(chord) == FP_SUBNORMAL && x && y) return tiny_chord;
        out.chord[i] = chord;
        if (!sum.add(chord)) return bad_sum;
    }
    out.chord_sum = sum.total();
    if (!std::isfinite(out.chord_sum)) return bad_sum;
    return stopped(cancel) ? cancelled : ok;
}
}  // namespace

extern "C" __declspec(dllexport) unsigned toon_domain_input_abi() noexcept { return 1; }

extern "C" __declspec(dllexport) I toon_domain_input(const Chunk* chunks, I count, I welded,
                                                       Output* out, const Cancel* cancel) noexcept {
    if (!chunks || !out || count < 1 || count > max_sources || (welded != 0 && welded != 1)
            || out->capacity < 1 || out->capacity > max_sources || !out->rows || !out->codes
            || !out->ranks || !out->xy || !out->w || !out->chord || !out->vertices) return bad_input;
    if (stopped(cancel)) return cancelled;
    try {
        return assemble(chunks, count, welded != 0, *out, cancel);
    } catch (const StopSort&) {
        return cancelled;
    } catch (...) {
        return out_of_memory;
    }
}

#pragma float_control(pop)

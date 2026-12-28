// SPDX-License-Identifier: GPL-3.0-or-later
// x64, /fp:precise. The caller pins all disjoint spans through each call.
// The checkpoint may request cancellation but must never edit the arrays.
// Discard the entire candidate on either negative status.
#include <cmath>
#include <cstdint>
#include <cfloat>
#include <emmintrin.h>

namespace cells_ba {
using I = std::int64_t;
using U = std::uintptr_t;
using Cell = std::uint16_t;
using Check = int (__cdecl*)();
constexpr I stride = 16384;
static_assert(sizeof(U) == 8 && sizeof(double) == 8);

struct Span { U begin, bytes; };
inline bool valid(const Span* spans, unsigned count) noexcept {
    constexpr U end = U(1) << 47;
    for (unsigned i = 0; i < count; ++i) {
        const auto a = spans[i];
        if (a.begin < 65536 || a.begin >= end || a.bytes > end-a.begin ||
            (a.begin & (i == 3 ? 1u : 7u))) return false;
        for (unsigned j = 0; j < i; ++j) {
            const auto b = spans[j];
            if (a.begin < b.begin+b.bytes && b.begin < a.begin+a.bytes) return false;
        }
    }
    return true;
}
struct Restore {
    unsigned csr;
    ~Restore() noexcept { _mm_setcsr(csr); }
};
inline bool dimension(double lo, double hi, I n) noexcept {
    if (!(std::isfinite(lo) && std::isfinite(hi) && lo <= hi)) return false;
    const double extent = (hi-lo)/4.;
    return extent <= double(n) && (n == 1 || extent > double(n-1));
}

struct Grid {
    __m128d lo, hi, last;

    // First bound extreme offscreen values to the screen rectangle. At
    // either edge the original post-divide clip yields 0 or last exactly:
    // n=max(1,ceil((hi-lo)/4)). The in-range subtraction is unchanged.
    inline __m128i index(__m128d p) const noexcept {
        const auto clipped = _mm_min_pd(hi,_mm_max_pd(lo,p));
        const auto position = _mm_mul_pd(_mm_sub_pd(clipped,lo),_mm_set1_pd(.25));
        return _mm_cvttpd_epi32(_mm_min_pd(position,last));
    }
    inline int locate(const double* row, I& x0, I& x1, I& y0, I& y1) const noexcept {
        const auto lower = _mm_loadu_pd(row), upper = _mm_loadu_pd(row+2);
        const auto ordered = _mm_cmple_pd(lower,upper);
        const auto finite = _mm_and_pd(_mm_cmpge_pd(lower,_mm_set1_pd(-DBL_MAX)),
                                       _mm_cmple_pd(upper,_mm_set1_pd(DBL_MAX)));
        if (_mm_movemask_pd(_mm_and_pd(ordered,finite)) != 3) return -1;
        if (_mm_movemask_pd(_mm_and_pd(_mm_cmpge_pd(upper,lo),_mm_cmple_pd(lower,hi))) != 3)
            return 0;
        const auto a = index(lower), b = index(upper);
        x0 = _mm_cvtsi128_si32(a);
        y0 = _mm_cvtsi128_si32(_mm_srli_si128(a,4));
        x1 = _mm_cvtsi128_si32(b);
        y1 = _mm_cvtsi128_si32(_mm_srli_si128(b,4));
        return 1;
    }
};

template<bool writing>
I build(const Grid& grid, I n, I nx, I ny, I limit, const double* bounds,
        Cell* cells, I* starts, I* cursor, I* items, Check check) noexcept {
    const I count = nx*ny;
    if constexpr (writing) {
        if (starts[0] != 0 || starts[count] != limit) return -2;
        for (I k = 0; k < count; ++k) {
            if (!(k % stride) && check()) return -1;
            if (starts[k] < 0 || starts[k] > starts[k+1] || starts[k+1] > limit ||
                cursor[k] != starts[k]) return -2;
        }
    } else {
        starts[0] = 0;
        for (I k = 0; k < count; ++k) {
            if (!(k % stride) && check()) return -1;
            starts[k+1] = 0;
        }
    }
    I total = 0, visits = 0;
    for (I row = 0; row < n; ++row) {
        if (!(row % stride) && check()) return -1;
        Cell* c = cells + 4*row;
        I x0, x1, y0, y1;
        const int selected = grid.locate(bounds+4*row,x0,x1,y0,y1);
        if (selected < 0) return -2;
        if (!selected) {
            if constexpr (writing) {
                if (c[0] != 65535 || c[1] || c[2] || c[3]) return -2;
            } else {
                c[0] = 65535;
                c[1] = c[2] = c[3] = 0;
            }
            continue;
        }
        if (x0 < 0 || y0 < 0 || x0 > x1 || y0 > y1 || x1 >= nx || y1 >= ny) return -2;
        // Recheck the actual bounds in mode 1. A plausible but wrong cell
        // assignment (including swapping equal-area rows) must not pass.
        if constexpr (writing) {
            if (c[0] != x0 || c[1] != x1 || c[2] != y0 || c[3] != y1) return -2;
        } else {
            c[0] = Cell(x0); c[1] = Cell(x1);
            c[2] = Cell(y0); c[3] = Cell(y1);
        }
        const I area = (x1-x0+1)*(y1-y0+1);
        if (area > limit-total) return -2;
        total += area;
        for (I y = y0; y <= y1; ++y) {
            const I base = y*nx;
            for (I k = base+x0; k <= base+x1; ++k) {
                if (!(visits++ % stride) && check()) return -1;
                if constexpr (writing) {
                    const I pos = cursor[k];
                    if (pos < 0 || pos >= limit || pos >= starts[k+1]) return -2;
                    items[pos] = row;
                    cursor[k] = pos+1;
                } else {
                    ++starts[k+1];
                }
            }
        }
    }
    if (visits != total || (writing && total != limit)) return -2;
    for (I k = 0; k < count; ++k) {
        if (!(k % stride) && check()) return -1;
        if constexpr (writing) {
            if (cursor[k] != starts[k+1]) return -2;
        } else {
            cursor[k] = starts[k];
            starts[k+1] += starts[k];
        }
    }
    if (starts[count] != total) return -2;
    return check() ? -1 : total;
}

I run(const I* job, Check check) noexcept {
    const Span header{reinterpret_cast<U>(job),12*sizeof(I)};
    if (!check || !valid(&header,1)) return -2;
    const I mode = job[0], n = job[1], nx = job[2], ny = job[3], limit = job[4];
    if ((mode != 0 && mode != 1) || n < 1 || n > 1500000 ||
        nx < 1 || nx > 65535 || ny < 1 || ny > 65535 || nx*ny > 20000000 ||
        limit < 0 || limit > 20000000 || job[11] || (!mode && job[10])) return -2;
    const U count = U(nx*ny);
    const Span spans[] = {
        header, {U(job[5]),40}, {U(job[6]),32*U(n)}, {U(job[7]),8*U(n)},
        {U(job[8]),8*(count+1)}, {U(job[9]),8*count}, {U(job[10]),8*U(limit)}
    };
    if (!valid(spans,mode && limit ? 7 : 6)) return -2;
    const unsigned csr = _mm_getcsr();
    if ((csr & 0xffc0u) != 0x1f80u) return -2;
    const Restore restore{csr};
    const auto* rect = reinterpret_cast<const double*>(job[5]);
    if (rect[4] != 4. || !dimension(rect[0],rect[2],nx) ||
        !dimension(rect[1],rect[3],ny)) return -2;
    const Grid grid{_mm_loadu_pd(rect),_mm_loadu_pd(rect+2),
                    _mm_set_pd(double(ny-1),double(nx-1))};
    const auto* bounds = reinterpret_cast<const double*>(job[6]);
    auto* cells = reinterpret_cast<Cell*>(job[7]);
    auto* starts = reinterpret_cast<I*>(job[8]);
    auto* cursor = reinterpret_cast<I*>(job[9]);
    auto* items = reinterpret_cast<I*>(job[10]);
    if (mode) return build<true>(grid,n,nx,ny,limit,bounds,cells,starts,cursor,items,check);
    return build<false>(grid,n,nx,ny,limit,bounds,cells,starts,cursor,items,check);
}
} // namespace cells_ba

extern "C" __declspec(dllexport) std::int64_t toon_cells_ba(
    const std::int64_t* job, int (__cdecl* check)()) noexcept {
    return cells_ba::run(job,check);
}

// SPDX-License-Identifier: GPL-3.0-or-later
// MSVC x64 /fp:precise, SSE2. The caller owns, sizes and pins each span and
// has separately certified the host's independent 2x4 matrix product order.
// A non-successful return invalidates ALL output spans, including prefixes.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <emmintrin.h>

namespace chords_ax {
using I = std::int64_t;
using U = std::uintptr_t;
using Token = std::atomic<bool>;
using V = __m128d;
static_assert(sizeof(double) == 8 && sizeof(U) == 8 && sizeof(I) == 8);

struct Span { U base, bytes; };
inline bool spans_ok(const Span* spans, unsigned count) noexcept {
    constexpr U end = U(1) << 47;
    for (unsigned i = 0; i < count; ++i) {
        const auto a = spans[i];
        if (a.base < 65536 || a.base >= end || a.bytes > end-a.base ||
            (i != 10 && (a.base & 7))) return false;
        for (unsigned j = 0; j < i; ++j) {
            const auto b = spans[j];
            if (a.base < b.base+b.bytes && b.base < a.base+a.bytes) return false;
        }
    }
    return true;
}
inline bool stopped(const Token* token) noexcept {
    return token && token->load(std::memory_order_relaxed);
}
struct Restore {
    unsigned csr;
    ~Restore() noexcept { _mm_setcsr(csr); }
};
inline V dup(double x) noexcept { return _mm_set1_pd(x); }
inline V mag(V v) noexcept { return _mm_andnot_pd(dup(-0.0), v); }
inline bool both(V test) noexcept { return _mm_movemask_pd(test) == 3; }
inline bool bounded(V v) noexcept {
    const V a = mag(v);
    return both(_mm_and_pd(_mm_cmple_pd(a,dup(0x1p80)),
                           _mm_or_pd(_mm_cmpeq_pd(a,_mm_setzero_pd()),_mm_cmpge_pd(a,dup(0x1p-120)))));
}
inline bool validate(const double* p, U count, const Token* cancel) noexcept {
    U i = 0;
    for (; i+1 < count; i += 2) {
        if (!(i & 1023) && stopped(cancel)) return false;
        if (!bounded(_mm_loadu_pd(p+i))) return false;
    }
    return i == count || bounded(dup(p[i]));
}
inline bool inside(V w, V lo, V hi) noexcept {
    return both(_mm_and_pd(_mm_cmpgt_pd(w,lo),_mm_cmplt_pd(w,hi)));
}
inline V project(V x, V y, V z, const double* row) noexcept {
    const V xy = _mm_add_pd(_mm_mul_pd(x,dup(row[0])),_mm_mul_pd(y,dup(row[1])));
    const V xyz = _mm_add_pd(xy,_mm_mul_pd(z,dup(row[2])));
    return _mm_add_pd(xyz,dup(row[3])); // 1.0 * m3, including signed zero
}
inline V interpolate(V endpoints, V uv) noexcept {
    const V a = _mm_unpacklo_pd(endpoints,endpoints);
    const V b = _mm_unpackhi_pd(endpoints,endpoints);
    return _mm_add_pd(a,_mm_mul_pd(uv,_mm_sub_pd(b,a)));
}

int run(const I* job, const Token* cancel) noexcept {
    const Span header{reinterpret_cast<U>(job), 13*sizeof(I)};
    if (!spans_ok(&header,1)) return 0;
    if (job[0] < 1 || job[0] > 2000000 || job[1] < 1 || job[1] > 65536 ||
        job[11] || job[12]) return 0;
    const U nv = static_cast<U>(job[0]), n = static_cast<U>(job[1]);
    const Span all[] = {
        header, {U(job[2]),24*nv}, {U(job[3]),16*n}, {U(job[4]),128}, {U(job[5]),40},
        {U(job[6]),48*n}, {U(job[7]),32*n}, {U(job[8]),16*n}, {U(job[9]),16*n},
        {U(job[10]),16*n}, {reinterpret_cast<U>(cancel),sizeof(Token)}
    };
    if (!spans_ok(all,cancel ? 11 : 10) || (reinterpret_cast<U>(cancel) % alignof(Token)) ||
        stopped(cancel)) return 0;
    const unsigned csr = _mm_getcsr();
    // Round to nearest, all traps masked, no DAZ/FTZ. Restore sticky flags
    // on every exit, even for a rejected signaling NaN.
    if ((csr & 0xffc0u) != 0x1f80u) return 0;
    const Restore restore{csr};
    const auto* points = reinterpret_cast<const double*>(job[2]);
    const auto* pairs = reinterpret_cast<const I*>(job[3]);
    const auto* matrix = reinterpret_cast<const double*>(job[4]);
    const auto* p = reinterpret_cast<const double*>(job[5]);
    auto* world = reinterpret_cast<double*>(job[6]);
    auto* xy = reinterpret_cast<double*>(job[7]);
    auto* depth = reinterpret_cast<double*>(job[8]);
    auto* interval = reinterpret_cast<double*>(job[9]);
    auto* w = reinterpret_cast<double*>(job[10]);
    for (int i = 0; i < 3; ++i)
        if (!(p[i] >= 0x1p-60 && p[i] <= 0x1p60)) return 0;
    if (!(p[1] > p[0] && p[3] >= 1. && p[3] <= 0x1p24 && p[4] >= 1. && p[4] <= 0x1p24))
        return 0;
    if (!validate(matrix,16,cancel) || !validate(points,3*nv,cancel)) return 0;
    // The inputs are multiples of 2^-172, bounded by 2^80. Even after
    // endpoint cancellation every nonzero matrix term is >= 2^-344 and
    // each dot has magnitude < 2^165. This includes the unused clip Z.
    const V lo = dup(p[0]), hi = dup(p[1]), minimum = dup(p[2]);
    const V half_width = dup(p[3]*0.5), half_height = dup(p[4]*0.5);
    const V one = dup(1.), two = dup(2.), uv = _mm_set_pd(1.,0.);
    for (U i = 0; i < n; ++i) {
        if (!(i & 511) && stopped(cancel)) return 0;
        const U ia = static_cast<U>(pairs[2*i]), ib = static_cast<U>(pairs[2*i+1]);
        if (ia >= nv || ib >= nv) return 0;
        const double* a = points+3*ia;
        const double* b = points+3*ib;
        const V x = _mm_set_pd(b[0],a[0]), y = _mm_set_pd(b[1],a[1]), z = _mm_set_pd(b[2],a[2]);
        // Strictly interior endpoints imply [0,1] even with rounded depth
        // differences: the outward numerator is at least the change in
        // magnitude by monotonicity. Equal depths retain the full interval.
        if (!inside(project(x,y,z,matrix+12),lo,hi)) return 0;
        const V u = interpolate(x,uv), v = interpolate(y,uv), t = interpolate(z,uv);
        const V weight = project(u,v,t,matrix+12);
        if (!inside(weight,lo,hi)) return 0;
        const V nx = _mm_div_pd(project(u,v,t,matrix),weight);
        const V ny = _mm_div_pd(project(u,v,t,matrix+4),weight);
        const V r = _mm_div_pd(minimum,weight);
        if (!both(_mm_and_pd(_mm_and_pd(_mm_cmple_pd(mag(nx),dup(0x1p80)),
                                        _mm_cmple_pd(mag(ny),dup(0x1p80))),
                             _mm_cmple_pd(mag(r),dup(0x1p80)))))
            return 0;
        const V px = _mm_mul_pd(_mm_add_pd(nx,one),half_width);
        const V py = _mm_mul_pd(_mm_add_pd(ny,one),half_height);
        const V nz = _mm_sub_pd(r,two);
        _mm_storeu_pd(world+6*i,  _mm_unpacklo_pd(nx,ny));
        _mm_storeu_pd(world+6*i+2,_mm_shuffle_pd(nz,nx,2));
        _mm_storeu_pd(world+6*i+4,_mm_unpackhi_pd(ny,nz));
        _mm_storeu_pd(xy+4*i,  _mm_unpacklo_pd(px,py));
        _mm_storeu_pd(xy+4*i+2,_mm_unpackhi_pd(px,py));
        _mm_storeu_pd(depth+2*i,_mm_sub_pd(two,r));
        _mm_storeu_pd(interval+2*i,uv);
        _mm_storeu_pd(w+2*i,weight);
    }
    return stopped(cancel) ? 0 : 1;
}
} // namespace chords_ax

extern "C" __declspec(dllexport) int toon_chords_ax(
    const std::int64_t* job, const std::atomic<bool>* cancel) noexcept {
    return chords_ax::run(job,cancel);
}

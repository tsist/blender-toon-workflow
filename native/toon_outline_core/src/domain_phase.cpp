// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <new>
#include <vector>

#include "phase_predicates.hpp"

#define CORE_API extern "C" __declspec(dllexport)
extern "C" int walk_boundary(const int*,const int*,int,int,int*,int*,int*,int*,int(__cdecl*)()) noexcept;
using Cancel = std::atomic<bool>;
CORE_API Cancel* core_cancel_create() noexcept { return new(std::nothrow) Cancel(false); }
CORE_API void core_cancel_set(Cancel* c) noexcept { if(c) c->store(true,std::memory_order_relaxed); }
CORE_API void core_cancel_free(Cancel* c) noexcept { delete c; }

namespace {
thread_local const Cancel* current_job;
int __cdecl cancelled() { return current_job && current_job->load(std::memory_order_relaxed); }
struct WalkScope {
    const Cancel* previous;
    explicit WalkScope(const Cancel* token):previous(current_job){current_job=token;}
    ~WalkScope(){current_job=previous;}
};
const double* point(const double* xy, int half) { return xy + 2*half; }

struct Chord { double x, y, arc; int axis; bool collapsed; };

Chord oriented(const std::vector<Chord>& chords, int half) {
    auto row = chords[half/2];
    if (half & 1) {
        row.x = -row.x;
        row.y = -row.y;
    }
    return row;
}

bool stopped(const Cancel* token) { return token && token->load(std::memory_order_relaxed); }

enum class Refusal { none, near_turn, nonfinite, failure };

bool geometry_columns(const double* xy, int count, double angle, const Cancel* token,
                      std::vector<Chord>& chords) {
    const bool measure_turn = angle > 0 && angle < 180;
    for (int i = 0; i < count; ++i) {
        if (!(i % 256) && stopped(token)) return false;
        const auto a = point(xy, 2*i), b = point(xy, 2*i+1);
        const double x = b[0]-a[0], y = b[1]-a[1];
        if (!std::isfinite(x) || !std::isfinite(y)) return false;
        // Arc rounding follows reference sqrt(x*x+y*y) independently of
        // the hypot used to normalize screen direction for turning.
        const double arc = std::sqrt(x*x + y*y);
        if (!std::isfinite(arc)) return false;
        auto& row = chords[i];
        row = {x, y, arc, !y ? 0 : !x ? 1 : -1, !x && !y};
        if (measure_turn && !row.collapsed) {
            const auto norm = std::hypot(x, y);
            if (!std::isfinite(norm) || !norm) return false;
            row.x /= norm;
            row.y /= norm;
        }
    }
    return true;
}

enum class Turn { retained, cut, ambiguous };

Turn split_turn(Chord a, Chord b, double angle) {
    if (a.collapsed || b.collapsed || angle == 0) return Turn::cut;
    if (angle == 180) return Turn::retained;
    // An axis-aligned chord has exact unit components. Two such chords
    // decide the strict-greater predicate even at exactly 90 degrees.
    if (a.axis >= 0 && b.axis >= 0) {
        const bool perpendicular = a.axis != b.axis;
        const bool opposed = a.x*b.x + a.y*b.y < 0.;
        const double degrees = perpendicular ? 90. : opposed ? 180. : 0.;
        return degrees > angle ? Turn::cut : Turn::retained;
    }
    const double degrees = std::atan2(std::abs(a.x*b.y-a.y*b.x), a.x*b.x+a.y*b.y)
                         * 57.29577951308232;
    // For general near-threshold turns CPython's and the host CRT's
    // hypot/atan2 can differ. The reference decides strict greater here.
    if (std::abs(degrees-angle) <= 1.e-10) return Turn::ambiguous;
    return degrees > angle ? Turn::cut : Turn::retained;
}

bool closed_orientation(const double* xy, const int* begin, const int* end,
                        const Cancel* token, int& sign) {
    toon_phase::ExactProducts area;
    const auto first = point(xy, *begin);
    auto previous = first;
    for (auto it = begin; it != end; ++it) {
        if (!((it-begin) % 256) && stopped(token)) return false;
        const auto start = point(xy, *it), stop = point(xy, *it ^ 1);
        // Include the connecting edge if adjacent topological endpoints
        // have different original coordinates on screen.
        area.cross(previous, start);
        area.cross(start, stop);
        previous = stop;
    }
    area.cross(previous, first);
    sign = area.sign();
    return true;
}

void flip(int* first,int* last) {
    std::reverse(first,last);
    for(;first!=last;++first)*first^=1;
}

struct Counts { int outputs=0, active=0, splits=0, reversed=0, suppressed=0, collapsed=0; };
}

// Orientation is 0 retained, 1 clockwise, or 2 counterclockwise.
// Return 2 reruns the frozen policy. stats[0] carries a Refusal reason.
static int solve_domain(int n,int vertices,const int* ends,const int* ranks,const double* xy,
    int canonical,double angle,int has_direction,double ux,double uy,int orientation,double minimum,
    Cancel* token,double* phase,double* arc,unsigned char* active,int* stats,
    const int* rows=nullptr, bool within_domain_threads=true) noexcept {
    if (n < 1 || n > 100000 || vertices < 1 || vertices > 2*n || !ends || !ranks || !xy ||
        !phase || !active || !stats || orientation < 0 || orientation > 2 ||
        !std::isfinite(angle) || !std::isfinite(minimum) ||
        (has_direction && (!std::isfinite(ux) || !std::isfinite(uy)))) return -2;
    std::fill(stats, stats+10, 0);
    try {
        WalkScope scope(token);
        std::vector<int> steps(n),offsets(n+1),terminals(2*n),degrees(vertices);
        const int chains=walk_boundary(ends,ranks,n,vertices,steps.data(),offsets.data(),terminals.data(),degrees.data(),cancelled);
        if (chains <= 0) return chains;
        std::vector<Chord> chords(n);
        if (!geometry_columns(xy, n, angle, token, chords)) {
            if (stopped(token)) return -1;
            stats[0] = static_cast<int>(Refusal::nonfinite);
            return 2;
        }
        int tips=0,branches=0,flat=0;
        for(int c=0;c<chains;++c) {
            const int a=terminals[2*c],b=terminals[2*c+1];
            if(a==b && degrees[a]==2)continue;
            for(int side=0;side<2;++side) {
                int vertex=side?b:a, half=steps[side?offsets[c+1]-1:offsets[c]];
                if(degrees[vertex]!=1)++branches;
                else if(chords[half/2].collapsed)++flat;
                else ++tips;
            }
        }
        std::atomic<Refusal> failure{Refusal::none};
        const auto refuse = [&](Refusal reason) {
            auto initial = Refusal::none;
            failure.compare_exchange_strong(initial, reason, std::memory_order_relaxed);
        };
        std::vector<Counts> totals(chains);
        #pragma omp parallel for schedule(dynamic,64) if(within_domain_threads && chains>256) num_threads(8)
        for(int c=0;c<chains;++c) {
            if (stopped(token) || failure.load(std::memory_order_relaxed) != Refusal::none) continue;
            try {
                auto begin=steps.data()+offsets[c], end=steps.data()+offsets[c+1];
                auto &sum=totals[c];
                bool loop=terminals[2*c]==terminals[2*c+1] && degrees[terminals[2*c]]==2;
                if(canonical) {
                    if(loop) {
                        if(*std::min_element(begin,end)&1) flip(begin,end);
                        std::rotate(begin,std::min_element(begin,end),end);
                    } else if(*begin>end[-1] || (end-begin==1 && (*begin&1))) flip(begin,end);
                }
                const int size=int(end-begin);
                std::vector<int> cuts;
                bool complete = true;
                for (int j = loop ? 0 : 1; angle >= 0 && j < size; ++j) {
                    if (!(j % 256) && stopped(token)) { complete = false; break; }
                    const auto before = oriented(chords, j ? begin[j-1] : end[-1]);
                    const auto after = oriented(chords, begin[j]);
                    const auto cut = split_turn(before, after, angle);
                    if (cut == Turn::ambiguous) {
                        refuse(Refusal::near_turn);
                        complete = false;
                        break;
                    }
                    if (cut == Turn::cut) cuts.push_back(j);
                }
                if (!complete) continue;
                const bool split=!cuts.empty();
                if(split && loop) {
                    int first=cuts.front();
                    std::rotate(begin,begin+first,end);
                    for(auto &k:cuts) k-=first;
                }
                if(cuts.empty() || cuts[0]!=0)cuts.insert(cuts.begin(),0);
                cuts.push_back(size);
                sum.outputs=int(cuts.size())-1;
                sum.splits=split?sum.outputs:0;
                for(int f=0;f<sum.outputs;++f) {
                    if (!(f % 256) && stopped(token)) break;
                    int* a=begin+cuts[f],*b=begin+cuts[f+1];
                    bool reverse=false;
                    if(loop && !split && orientation) {
                        int sign;
                        if (!closed_orientation(xy, a, b, token, sign)) break;
                        reverse = orientation == 1 ? sign > 0 : sign < 0;
                    } else if((!loop || split) && has_direction) {
                        const auto start = point(xy,*a), stop = point(xy,b[-1]^1);
                        const double dx = stop[0]-start[0], dy = stop[1]-start[1];
                        if (!std::isfinite(dx) || !std::isfinite(dy)) {
                            refuse(Refusal::nonfinite);
                            break;
                        }
                        reverse = toon_phase::points_against(dx, dy, ux, uy);
                    }
                    if(reverse){flip(a,b);++sum.reversed;}
                    double total=0;
                    for (auto it = a; it != b; ++it) {
                        if (!((it-a) % 256) && stopped(token)) break;
                        total += chords[*it / 2].arc;
                    }
                    if (stopped(token)) break;
                    if (!std::isfinite(total)) { refuse(Refusal::nonfinite); break; }
                    const bool keep=total>=minimum;
                    if(keep)++sum.active;else sum.suppressed+=int(b-a);
                    double prefix=0;
                    for(auto it=a;it!=b;++it) {
                        if (!((it-a) % 256) && stopped(token)) break;
                        const int h=*it;
                        const int source = h / 2;
                        const int row = rows ? rows[source] : source;
                        const int half = (2*row) | (h & 1);
                        const double len=chords[source].arc,stop=prefix+len;
                        phase[half]=total?prefix/total:0;phase[half^1]=total?stop/total:0;
                        if (arc) { arc[half]=prefix;arc[half^1]=stop; }
                        active[row]=keep;
                        sum.collapsed|=len>0 && prefix==stop;
                        prefix=stop;
                    }
                }
            } catch(...) { refuse(Refusal::failure); }
        }
        if(cancelled())return -1;
        const auto failed = failure.load(std::memory_order_relaxed);
        if (failed != Refusal::none) {
            stats[0] = static_cast<int>(failed);
            return 2;
        }
        stats[0]=chains;stats[7]=tips;stats[8]=branches;stats[9]=flat;
        for(const auto &v:totals){stats[1]+=v.outputs;stats[2]+=v.active;stats[3]+=v.splits;stats[4]+=v.reversed;stats[5]+=v.suppressed;stats[6]|=v.collapsed;}
        return 0;
    } catch(...){return -2;}
}

CORE_API int core_domain_phase(int n,int vertices,const int* ends,const int* ranks,const double* xy,
    int canonical,double angle,int has_direction,double ux,double uy,int orientation,double minimum,
    Cancel* token,double* phase,double* arc,unsigned char* active,int* stats) noexcept {
    if (!arc) return -2;
    return solve_domain(n,vertices,ends,ranks,xy,canonical,angle,has_direction,ux,uy,orientation,minimum,
                        token,phase,arc,active,stats);
}

namespace {
struct PhaseDomain {
    const int *ends, *ranks, *rows;
    const double* xy;
    double *phase, *arc;
    unsigned char* active;
    int* stats;
    double angle, ux, uy, minimum;
    int count, vertices, capacity, canonical, has_direction, orientation, status;
};
}

CORE_API unsigned core_domain_phase_batch_abi() noexcept { return 1; }

CORE_API int core_domain_phase_batch(PhaseDomain* domains, int count, Cancel* token) noexcept {
    constexpr int max_domains = 4096, max_rows = 1000000;
    if (!domains || count < 1 || count > max_domains) return -2;
    int rows = 0;
    for (int i = 0; i < count; ++i) {
        const auto& d = domains[i];
        if (stopped(token)) return -1;
        if (!d.rows || d.count < 1 || d.count > 100000 || d.count > max_rows-rows || d.capacity < d.count
                || d.capacity > max_rows) return -2;
        int previous = -1;
        for (int row = 0; row < d.count; ++row) {
            if (!(row & 1023) && stopped(token)) return -1;
            const int index = d.rows[row];
            if (index <= previous || index >= d.capacity) return -2;
            previous = index;
        }
        rows += d.count;
    }
    const bool across_domains = count > 2 && rows >= 4096;
    // Python's domain collector partitions each author storage block into
    // disjoint source rows. A native failure declines only its own domain.
    #pragma omp parallel for schedule(dynamic,1) if(across_domains) num_threads(6)
    for (int i = 0; i < count; ++i) {
        auto& d = domains[i];
        if (stopped(token)) { d.status = -1; continue; }
        d.status = solve_domain(d.count,d.vertices,d.ends,d.ranks,d.xy,d.canonical,d.angle,
                                d.has_direction,d.ux,d.uy,d.orientation,d.minimum,token,d.phase,d.arc,
                                d.active,d.stats,d.rows,!across_domains);
    }
    return stopped(token) ? -1 : 0;
}


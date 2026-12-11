// SPDX-License-Identifier: GPL-3.0-or-later
// Shared declarations for calls between the unified DLL's translation units.
#pragma once

#include <atomic>
#include <cstdint>

namespace toon::outline::ortho {
using Index = std::int64_t;

struct ProjectionObject {
    const void* points;
    const void* triangles;
    const std::uint8_t* valid;
    Index point_count, triangle_count, point_width, triangle_width, offset, domain;
};

struct ProjectionCamera {
    const double* view;
    const double* mvp;
    double width, height, xmin, ymin, xmax, ymax, pixel;
    Index nx, ny, reference_limit, byte_limit, workers;
};

struct ProjectionView {
    const double* xy;
    const double* depth;
    const double* bounds;
    const Index* vertices;
    const Index* starts;
    const Index* items;
    const std::int32_t* domain;
    const std::int32_t* object;
    const std::int32_t* source;
    Index count, references, degenerates, bytes;
};

struct CoverageBlock {
    const double* xy;
    const Index* pairs;
    const double* depth;
    const double* window;
    const double* clip_w;
    const std::uint8_t* local;
    Index count, offset, domain;
};

struct CoverageScene {
    const Index* grid_starts;
    const Index* grid_items;
    const Index* grid_support;
    const double* grid_bounds;
    const double* triangle_xy;
    const double* triangle_depth;
    const Index* triangle_vertices;
    const std::int32_t* domain;
    const std::int32_t* triangle_object;
    const std::int32_t* triangle_source;
    const Index* object_triangles;
    const std::uint8_t* object_has_polygon;
    Index grid_x, grid_y, item_count, triangle_count, object_count, cache_entries, cache_bytes,
          pair_limit, piece_limit, byte_limit, workers;
    double xmin, ymin, grid_px, width, height, margin, near_plane, far_plane;
};

struct CoverageSourceResult {
    Index block, index, visible_first, visible_last, hidden_first, hidden_last, exact_first, exact_last;
    double screen_first, screen_last;
    Index single, zeros, counts[5], accepted;
};

struct CoverageView {
    const CoverageSourceResult* rows;
    const double* visible;
    const double* hidden;
    const std::uint8_t* visible_category;
    const std::uint8_t* hidden_category;
    const Index* exact;
    Index count, visible_count, hidden_count, exact_count, pages, raw_pairs, admitted_pairs, offscreen, hits, misses,
          cache_peak_bytes, cache_peak_entries, largest, workers, output_bytes, status;
};

struct CoverageExactStats {
    Index attempted = 0;
    Index solved = 0;
    Index rejected = 0;
    Index exact_coefficients = 0;
    Index zero_area = 0;
    Index uncertified_clip = 0;
    Index tied_depth = 0;
    Index arithmetic_fallback = 0;

    void collect(const CoverageExactStats& page) noexcept {
        attempted += page.attempted;
        solved += page.solved;
        rejected += page.rejected;
        exact_coefficients += page.exact_coefficients;
        zero_area += page.zero_area;
        uncertified_clip += page.uncertified_clip;
        tied_depth += page.tied_depth;
        arithmetic_fallback += page.arithmetic_fallback;
    }
};
}

extern "C" __declspec(dllexport) void* toon_projected_ortho_frame(
    const toon::outline::ortho::ProjectionObject*, toon::outline::ortho::Index,
    const toon::outline::ortho::ProjectionCamera*, const std::atomic<bool>*,
    toon::outline::ortho::ProjectionView*, toon::outline::ortho::Index*) noexcept;
extern "C" __declspec(dllexport) void toon_projected_frame_close(void*) noexcept;
extern "C" __declspec(dllexport) void* toon_object_frame_coverage_exact(
    const toon::outline::ortho::CoverageScene*, const toon::outline::ortho::CoverageBlock*, toon::outline::ortho::Index,
    const std::atomic<bool>*, toon::outline::ortho::CoverageView*, toon::outline::ortho::CoverageExactStats*) noexcept;
extern "C" __declspec(dllexport) void toon_object_frame_release(void*) noexcept;

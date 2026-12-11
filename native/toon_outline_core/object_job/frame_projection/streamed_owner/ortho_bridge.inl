// SPDX-License-Identifier: GPL-3.0-or-later
#include "streamed_api.hpp"

namespace {
template<class Match>
bool ordered_blocks(Index object_count, const CoverageBlock* blocks, Index block_count,
                    const JobLimits& limits, Match matches) noexcept {
    if (object_count <= 0 || object_count > 4096 || !blocks || block_count <= 0 || block_count > object_count ||
        !std::isfinite(limits.margin) || limits.margin < 0. ||
        !(std::isfinite(limits.near_plane) && std::isfinite(limits.far_plane) && limits.near_plane < limits.far_plane))
        return false;
    Index previous = -1;
    for (Index i = 0; i < block_count; ++i) {
        const auto& block = blocks[i];
        if (block.domain <= previous || block.domain >= object_count || !matches(block) ||
            block.count <= 0 || !block.xy || !block.pairs || !block.depth || !block.window || !block.clip_w || !block.local)
            return false;
        previous = block.domain;
    }
    return true;
}

bool input_matches(const ProjectionObject* objects, Index object_count, const CoverageBlock* blocks,
                   Index block_count, const JobLimits& limits) noexcept {
    return objects && ordered_blocks(object_count, blocks, block_count, limits, [&](const CoverageBlock& block) {
        return block.domain == objects[block.domain].domain && block.offset == objects[block.domain].offset;
    });
}

bool submit_coverage(Job& job, const ProjectionCamera& camera, const Index* triangle_sizes, Index object_count,
                     const CoverageBlock* blocks, Index block_count, const std::uint8_t* object_has_polygon,
                     const JobLimits& limits, const std::atomic<bool>* token, Clock::time_point started,
                     JobView& result) noexcept {
    const auto& index = result.projection;
    const CoverageScene scene{
        index.starts, index.items, index.vertices, index.bounds, index.xy, index.depth, index.vertices,
        index.domain, index.object, index.source, triangle_sizes, object_has_polygon,
        camera.nx, camera.ny, index.references, index.count, object_count,
        limits.cache_entries, limits.cache_bytes, limits.pair_limit, limits.piece_limit, limits.coverage_bytes,
        limits.workers, camera.xmin, camera.ymin, camera.pixel, camera.width, camera.height,
        limits.margin, limits.near_plane, limits.far_plane,
    };
    job.coverage = toon_object_frame_coverage_exact(&scene, blocks, block_count, token, &result.coverage, &result.exact);
    result.coverage_seconds = std::chrono::duration<double>(Clock::now() - started).count();
    return job.coverage && !cancelled(token);
}
}

extern "C" __declspec(dllexport) void* toon_ortho_frame_job_submit_streamed(
    void* projected, const CoverageBlock* blocks, Index block_count, const std::uint8_t* object_has_polygon,
    const JobLimits* limits, const std::atomic<bool>* token, JobView* output) noexcept {
    if (!output) return nullptr;
    *output = {};
    if (cancelled(token)) {
        output->status = -1;
        return nullptr;
    }
    StreamedProjectionLayout layout{};
    if (!limits || !object_has_polygon || !toon_projected_stream_layout(projected, &layout) ||
        !ordered_blocks(layout.object_count, blocks, block_count, *limits, [&](const CoverageBlock& block) {
            return block.offset == layout.offsets[block.domain];
        })) return nullptr;

    // This is the same extent that the stock Python bridge derives from the
    // source window margin. A stale or mismatched projection cannot be used.
    const auto& camera = *layout.camera;
    if (camera.xmin != -limits->margin || camera.ymin != -limits->margin ||
        camera.xmax != camera.width + limits->margin || camera.ymax != camera.height + limits->margin)
        return nullptr;

    try {
        auto job = std::make_unique<Job>();
        JobView result{};
        result.projection = layout.projection;
        result.projection_seconds = layout.seal_wall_seconds;
        if (!submit_coverage(*job, camera, layout.triangle_counts, layout.object_count,
                             blocks, block_count, object_has_polygon, *limits, token, Clock::now(), result)) {
            output->status = cancelled(token) ? -1 : result.coverage.status;
            return nullptr;
        }
        // Nothing can throw after this point. A decline or cancellation has
        // left the projection with its caller up to and including the check.
        job->projection_close = toon_projected_stream_frame_close;
        job->projection = projected;
        result.status = 1;
        *output = result;
        return job.release();
    } catch (...) {
        if (cancelled(token)) output->status = -1;
        return nullptr;
    }
}

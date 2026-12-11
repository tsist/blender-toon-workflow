// SPDX-License-Identifier: GPL-3.0-or-later
#include "../../ortho_frame_job/primitives.hpp"

#include <chrono>
#include <cmath>
#include <memory>
#include <vector>

namespace {
using namespace toon::outline::ortho;
using Clock = std::chrono::steady_clock;

struct JobLimits {
    Index cache_entries, cache_bytes, pair_limit, piece_limit, coverage_bytes, workers;
    double margin, near_plane, far_plane;
};

struct JobView {
    ProjectionView projection;
    CoverageView coverage;
    CoverageExactStats exact;
    double projection_seconds, coverage_seconds;
    Index status;
};

struct Job {
    void* projection = nullptr;
    void* coverage = nullptr;
    void (*projection_close)(void*) noexcept = toon_projected_frame_close;

    ~Job() {
        toon_object_frame_release(coverage);
        projection_close(projection);
    }
};

bool cancelled(const std::atomic<bool>* token) noexcept {
    return token && token->load(std::memory_order_relaxed);
}

}

#include "ortho_bridge.inl"

extern "C" __declspec(dllexport) std::uint32_t toon_ortho_frame_job_abi() noexcept { return 1; }

extern "C" __declspec(dllexport) void* toon_ortho_frame_job_submit(
    const ProjectionObject* objects, Index object_count, const ProjectionCamera* camera,
    const CoverageBlock* blocks, Index block_count, const std::uint8_t* object_has_polygon,
    const JobLimits* limits, const std::atomic<bool>* token, JobView* output) noexcept {
    if (!output) return nullptr;
    *output = {};
    if (cancelled(token)) {
        output->status = -1;
        return nullptr;
    }
    if (!camera || !object_has_polygon || !limits || !input_matches(objects, object_count, blocks, block_count, *limits))
        return nullptr;
    try {
        auto job = std::make_unique<Job>();
        JobView result{};
        Index projection_status = 0;
        const auto start_projection = Clock::now();
        job->projection = toon_projected_ortho_frame(objects, object_count, camera, token,
                                                     &result.projection, &projection_status);
        result.projection_seconds = std::chrono::duration<double>(Clock::now() - start_projection).count();
        if (!job->projection) {
            output->status = projection_status;
            return nullptr;
        }
        const auto start_coverage = Clock::now();
        std::vector<Index> triangle_sizes;
        triangle_sizes.reserve(static_cast<std::size_t>(object_count));
        for (Index i = 0; i < object_count; ++i) triangle_sizes.push_back(objects[i].triangle_count);
        if (!submit_coverage(*job, *camera, triangle_sizes.data(), object_count,
                             blocks, block_count, object_has_polygon, *limits, token, start_coverage, result)) {
            output->status = cancelled(token) ? -1 : result.coverage.status;
            return nullptr;
        }
        result.status = 1;
        *output = result;
        return job.release();
    } catch (...) {
        if (cancelled(token)) output->status = -1;
        return nullptr;
    }
}

extern "C" __declspec(dllexport) void toon_ortho_frame_job_close(void* handle) noexcept {
    delete static_cast<Job*>(handle);
}

// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "../../ortho_frame_job/primitives.hpp"

namespace toon::outline::ortho {
struct StreamedProjectionLayout {
    ProjectionView projection;
    const ProjectionCamera* camera;
    const Index* offsets;
    const Index* triangle_counts;
    Index object_count;
    double stage_task_wall_sum_seconds, stage_wall_span_seconds, seal_wall_seconds;
};
}

extern "C" bool toon_projected_stream_layout(
    const void*, toon::outline::ortho::StreamedProjectionLayout*) noexcept;
extern "C" {
__declspec(dllexport) std::uint32_t toon_projected_stream_abi() noexcept;
__declspec(dllexport) void* toon_projected_stream_begin(
    const toon::outline::ortho::ProjectionCamera*, toon::outline::ortho::Index) noexcept;
__declspec(dllexport) toon::outline::ortho::Index toon_projected_stream_stage(
    void*, toon::outline::ortho::Index, const toon::outline::ortho::ProjectionObject*) noexcept;
__declspec(dllexport) void* toon_projected_stream_finish(
    void*, toon::outline::ortho::Index, toon::outline::ortho::ProjectionView*,
    toon::outline::ortho::Index*) noexcept;
__declspec(dllexport) bool toon_projected_stream_times(const void*, double*, double*, double*) noexcept;
__declspec(dllexport) void toon_projected_stream_cancel(void*) noexcept;
__declspec(dllexport) void toon_projected_stream_close(void*) noexcept;
__declspec(dllexport) void toon_projected_stream_frame_close(void*) noexcept;
}

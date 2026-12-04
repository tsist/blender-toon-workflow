// SPDX-License-Identifier: GPL-3.0-or-later
#include <array>
#include <chrono>
#include <mutex>

#include "streamed_api.hpp"

#ifdef TOON_STREAMED_PROJECTION_COMBINED
namespace streamed_projection {
using ::Object;
using ::Camera;
using ::View;
using ::Frame;
using ::Screen;
using ::StopScope;
using ::stopped;
using ::binary64_environment;
using ::valid_camera_shape;
using ::valid_mesh;
using ::project_points;
using ::scatter_triangles;
using ::ordered_grid;
}
#else
#include "projection_pieces.inl"
#endif

namespace streamed_projection {
using Clock = std::chrono::steady_clock;
using Layout = toon::outline::ortho::StreamedProjectionLayout;
enum class Phase { open, finishing, finished, declined };
enum class SlotState { unused, writing, ready };

struct Slot {
    Object mesh{};
    std::unique_ptr<Screen[]> screen;
    I valid_rows = 0;
    SlotState state = SlotState::unused;
};

struct Projected {
    Projected(const Camera& input, I count)
        : camera(input), offsets(static_cast<std::size_t>(count)), triangle_counts(offsets.size()) {
        std::copy_n(input.view, view.size(), view.begin());
        std::copy_n(input.mvp, mvp.size(), mvp.begin());
        camera.view = view.data();
        camera.mvp = mvp.data();
    }

    Layout layout() const noexcept {
        return {columns.view(), &camera, offsets.data(), triangle_counts.data(),
            static_cast<I>(offsets.size()), stage_task_wall_sum, stage_wall_span, seal_wall};
    }

    Frame columns;
    std::array<double, 16> view{}, mvp{};
    Camera camera;
    std::vector<I> offsets, triangle_counts;
    double stage_task_wall_sum = 0., stage_wall_span = 0., seal_wall = 0.;
};

struct Stream {
    Stream(const Camera& input, I limit)
        : camera(input), slots(static_cast<std::size_t>(limit)) {
        std::copy_n(input.view, view.size(), view.begin());
        std::copy_n(input.mvp, mvp.size(), mvp.begin());
        camera.view = view.data();
        camera.mvp = mvp.data();
    }

    static I fixed_bytes(I slot_count, I slot_capacity) noexcept {
        return sizeof(Stream) + sizeof(Projected) + slot_capacity * sizeof(Slot)
            + (3 * slot_count + 1) * sizeof(I);
    }

    I fixed_bytes() const noexcept {
        return fixed_bytes(static_cast<I>(slots.size()), static_cast<I>(slots.capacity()));
    }

    I stopped_status() const noexcept {
        return cancel.load(std::memory_order_relaxed) ? -1 : 0;
    }

    std::array<double, 16> view{}, mvp{};
    Camera camera;
    std::vector<Slot> slots;
    std::atomic<bool> cancel{false};
    std::mutex mutex;
    Phase phase = Phase::open;
    I staged_bytes = 0;
    I active = 0;
    I ready = 0;
    Clock::time_point first_stage = Clock::time_point::max(), last_stage{};
    Clock::duration stage_sum{};
};

bool admissible_mesh(const Object& mesh, I ordinal) noexcept {
    // An empty slot may have null storage. Its ordinal still participates in
    // the final object layout and its vertex offset must match the prefix.
    if (mesh.point_count == 0 && mesh.triangle_count == 0) {
        const std::uint8_t sentinel = 0;
        auto present = mesh;
        present.points = present.triangles = present.valid = &sentinel;
        return mesh.domain == ordinal && valid_mesh(present);
    }
    return mesh.domain == ordinal && valid_mesh(mesh);
}

bool valid_row_count(const Object& mesh, I& rows) noexcept {
    rows = 0;
    for (I i = 0; i < mesh.triangle_count; ++i) {
        if (!(i % 2048) && stopped()) return false;
        if (mesh.valid[i] > 1) return false;
        rows += mesh.valid[i];
    }
    return !stopped();
}

I carry_slot(Stream& owner, Slot& slot, const Object& mesh, I rows,
             std::unique_ptr<Screen[]> screen, bool success, Clock::time_point begin) noexcept {
    std::lock_guard<std::mutex> lock(owner.mutex);
    --owner.active;
    if (!success || owner.stopped_status() || owner.phase != Phase::open) {
        if (!owner.stopped_status()) owner.phase = Phase::declined;
        return owner.stopped_status();
    }
    slot.mesh = mesh;
    // Position input is consumed synchronously by stage(). Only the detached
    // triangle/index spans need to be kept by the caller through finish().
    slot.mesh.points = nullptr;
    slot.screen = std::move(screen);
    slot.valid_rows = rows;
    slot.state = SlotState::ready;
    const auto end = Clock::now();
    owner.first_stage = std::min(owner.first_stage, begin);
    owner.last_stage = std::max(owner.last_stage, end);
    owner.stage_sum += end - begin;
    ++owner.ready;
    return 1;
}

bool finish_stream(Stream& owner, I count, Projected& result) {
    std::vector<I> starts(static_cast<std::size_t>(count + 1), 0);
    I raw = 0, offset = 0;
    for (I i = 0; i < count; ++i) {
        const auto& slot = owner.slots[i];
        if (stopped() || slot.mesh.offset != offset) return false;
        result.offsets[i] = offset;
        result.triangle_counts[i] = slot.mesh.triangle_count;
        offset += slot.mesh.point_count;
        raw += slot.mesh.triangle_count;
        starts[i + 1] = starts[i] + slot.valid_rows;
    }
    const auto rows = starts[count];
    auto& frame = result.columns;
    frame.xy.resize(6 * rows);
    frame.depth.resize(3 * rows);
    frame.bounds.resize(4 * rows);
    frame.vertices.resize(3 * rows);
    frame.domain.resize(rows);
    frame.object.resize(rows);
    frame.source.resize(rows);
    frame.degenerates = raw - rows;

    std::atomic<bool> failed{false};
    const auto workers = static_cast<int>(std::min<I>({count, owner.camera.workers, 8, omp_get_max_threads()}));
    #pragma omp parallel for schedule(dynamic, 1) num_threads(workers) if(count > 1)
    for (I i = 0; i < count; ++i) {
        StopScope worker_stop(&owner.cancel);
        auto& slot = owner.slots[i];
        if (!failed.load(std::memory_order_relaxed)) {
            const auto fill = slot.mesh.triangle_width == 4 ? scatter_triangles<std::int32_t> : scatter_triangles<I>;
            if (stopped() || !binary64_environment() ||
                !fill(slot.mesh, slot.screen.get(), i, starts[i], starts[i + 1], frame))
                failed.store(true, std::memory_order_relaxed);
        }
        slot.screen.reset();
    }
    if (stopped() || failed.load(std::memory_order_relaxed)) return false;

    // The per-object scratch has been released. The original builder checks
    // the projected slabs, its temporary columns, and the CSR reference cap.
    return ordered_grid(owner.camera, frame) && !stopped();
}
}

extern "C" __declspec(dllexport) std::uint32_t toon_projected_stream_abi() noexcept { return 1; }

extern "C" __declspec(dllexport) void* toon_projected_stream_begin(
    const toon::outline::ortho::ProjectionCamera* camera, I slot_limit) noexcept {
    using streamed_projection::Stream;
    using streamed_projection::valid_camera_shape;
    // The caller only transfers storage ownership here. Arithmetic gates belong to stage and finish.
    if (slot_limit <= 0 || slot_limit > 4096 || !valid_camera_shape(camera) ||
        camera->byte_limit <= Stream::fixed_bytes(slot_limit, slot_limit)) return nullptr;
    try {
        auto owner = std::make_unique<Stream>(*camera, slot_limit);
        owner->camera.byte_limit -= owner->fixed_bytes();
        return owner->camera.byte_limit > 0 ? owner.release() : nullptr;
    } catch (...) {
        return nullptr;
    }
}

extern "C" __declspec(dllexport) I toon_projected_stream_stage(
    void* handle, I ordinal, const toon::outline::ortho::ProjectionObject* mesh) noexcept {
    using namespace streamed_projection;
    if (!handle || !mesh) return 0;
    auto& owner = *static_cast<Stream*>(handle);
    if (const auto status = owner.stopped_status()) return status;
    if (ordinal < 0 || static_cast<std::size_t>(ordinal) >= owner.slots.size()) return 0;
    const auto begin = streamed_projection::Clock::now();
    auto& slot = owner.slots[ordinal];
    {
        std::lock_guard<std::mutex> lock(owner.mutex);
        if (owner.phase != Phase::open || slot.state != SlotState::unused) return owner.stopped_status();
        if (!admissible_mesh(*mesh, ordinal)) {
            owner.phase = Phase::declined;
            return 0;
        }
        slot.state = SlotState::writing;
        ++owner.active;
    }
    streamed_projection::StopScope stage_stop(&owner.cancel);
    I rows = 0;
    bool ok = streamed_projection::binary64_environment() && valid_row_count(*mesh, rows);
    std::unique_ptr<streamed_projection::Screen[]> screen;
    if (ok) {
        constexpr I bytes_per_row = 13 * sizeof(double) + 3 * sizeof(I) + 3 * sizeof(std::int32_t);
        const I bytes = sizeof(streamed_projection::Screen) * mesh->point_count + bytes_per_row * rows;
        {
            std::lock_guard<std::mutex> lock(owner.mutex);
            ok = !streamed_projection::stopped() && owner.phase == Phase::open
                && bytes <= owner.camera.byte_limit - owner.staged_bytes;
            if (ok) owner.staged_bytes += bytes;
        }
        if (ok && mesh->point_count) {
            try {
                screen = std::make_unique<streamed_projection::Screen[]>(mesh->point_count);
                ok = mesh->point_width == 4 ? project_points<float>(*mesh, owner.camera, screen.get())
                                           : project_points<double>(*mesh, owner.camera, screen.get());
            } catch (...) {
                ok = false;
            }
        }
    }
    return carry_slot(owner, slot, *mesh, rows, std::move(screen), ok, begin);
}

extern "C" __declspec(dllexport) void* toon_projected_stream_finish(
    void* handle, I count, toon::outline::ortho::ProjectionView* view, I* status) noexcept {
    using namespace streamed_projection;
    if (!view || !status) return nullptr;
    *view = {};
    *status = 0;
    if (!handle) return nullptr;
    auto& owner = *static_cast<Stream*>(handle);
    streamed_projection::StopScope finish_stop(&owner.cancel);
    const auto start = streamed_projection::Clock::now();
    {
        std::lock_guard<std::mutex> lock(owner.mutex);
        *status = owner.stopped_status();
        if (*status || owner.phase != Phase::open || owner.active || !count || count != owner.ready) return nullptr;
        for (I i = 0; i < count; ++i) {
            if (owner.slots[i].state != SlotState::ready) return nullptr;
        }
        owner.phase = Phase::finishing;
    }
    bool success = false;
    std::unique_ptr<Projected> frame;
    try {
        if (!streamed_projection::stopped() && streamed_projection::binary64_environment()) {
            frame = std::make_unique<Projected>(owner.camera, count);
            success = finish_stream(owner, count, *frame);
        }
    } catch (...) {
        success = false;
    }
    {
        std::lock_guard<std::mutex> lock(owner.mutex);
        *status = owner.stopped_status();
        if (*status || !success) {
            owner.phase = Phase::declined;
            return nullptr;
        }
        owner.phase = Phase::finished;
        frame->stage_task_wall_sum = std::chrono::duration<double>(owner.stage_sum).count();
        frame->stage_wall_span = std::chrono::duration<double>(owner.last_stage - owner.first_stage).count();
        frame->seal_wall = std::chrono::duration<double>(streamed_projection::Clock::now() - start).count();
        *view = frame->columns.view();
        *status = 1;
    }
    return frame.release();
}

extern "C" __declspec(dllexport) void toon_projected_stream_cancel(void* handle) noexcept {
    if (handle) static_cast<streamed_projection::Stream*>(handle)->cancel.store(true, std::memory_order_relaxed);
}

extern "C" __declspec(dllexport) void toon_projected_stream_close(void* handle) noexcept {
    // The caller drains all calls on the input handle before closing it.
    delete static_cast<streamed_projection::Stream*>(handle);
}

extern "C" __declspec(dllexport) void toon_projected_stream_frame_close(void* handle) noexcept {
    delete static_cast<streamed_projection::Projected*>(handle);
}

extern "C" bool toon_projected_stream_layout(
    const void* handle, toon::outline::ortho::StreamedProjectionLayout* result) noexcept {
    if (!handle || !result) return false;
    *result = static_cast<const streamed_projection::Projected*>(handle)->layout();
    return true;
}

extern "C" __declspec(dllexport) bool toon_projected_stream_times(
    const void* handle, double* stage_task_wall_sum, double* stage_wall_span, double* seal_wall) noexcept {
    if (!handle || !stage_task_wall_sum || !stage_wall_span || !seal_wall) return false;
    const auto& frame = *static_cast<const streamed_projection::Projected*>(handle);
    *stage_task_wall_sum = frame.stage_task_wall_sum;
    *stage_wall_span = frame.stage_wall_span;
    *seal_wall = frame.seal_wall;
    return true;
}

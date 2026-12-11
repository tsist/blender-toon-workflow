// SPDX-License-Identifier: GPL-3.0-or-later
extern "C" __declspec(dllexport) void* toon_world_mesh_piece_create() noexcept {
    try { return new mesh_scene::Piece; } catch (...) { return nullptr; }
}

extern "C" __declspec(dllexport) void toon_world_mesh_piece_cancel(void* handle) noexcept {
    if (handle) static_cast<mesh_scene::Piece*>(handle)->cancelled.store(true, std::memory_order_relaxed);
}

extern "C" __declspec(dllexport) void toon_world_mesh_piece_close(void* handle) noexcept {
    delete static_cast<mesh_scene::Piece*>(handle);
}

extern "C" __declspec(dllexport) int toon_world_mesh_piece_build(void* handle, const WorldInput* input) noexcept {
    if (!handle || !input) return -2;
    try { return mesh_scene::prepare(*static_cast<mesh_scene::Piece*>(handle), *input); }
    catch (...) { return -3; }
}

extern "C" __declspec(dllexport) int toon_world_mesh_scene(
        void* result, const mesh_scene::Piece* const* pieces, std::uint64_t piece_count,
        WorldColumns* columns, std::uint64_t count, unsigned threads) noexcept {
    if (!result) return -2;
    auto& job = *static_cast<Job*>(result);
    if (!pieces || !columns || !piece_count || piece_count > 4096 || count > max_triangles || !threads
        || (count && (!columns->triangles || !columns->vertices || !columns->references || !columns->tags))) {
        job.result = {};
        return -2;
    }
    int status;
    try {
        status = mesh_scene::finish(job, pieces, static_cast<std::size_t>(piece_count), *columns, count, threads);
    } catch (...) {
        status = -3;
    }
    if (status) job.result = {};
    return status;
}

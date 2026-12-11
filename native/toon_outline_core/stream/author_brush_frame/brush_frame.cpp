// SPDX-License-Identifier: GPL-3.0-or-later
// Use the release's reduction emitter inside the same translation unit and DLL.
#include "../../author_job/resident_layer/resident_brush.cpp"

#include <cfenv>
#include <chrono>
#include <immintrin.h>
#include <limits>
#include <memory>
#include <vector>

namespace {
constexpr double primitive_limit = 4'000'000.;
constexpr double float_limit = std::numeric_limits<float>::max();
constexpr double float_tiny = std::numeric_limits<float>::min();
constexpr double epsilon = std::numeric_limits<double>::epsilon();
constexpr double safe_phase_extent = 0x1p-400;

enum class Preparation : I {
    ready,
    reference,
    projection,
    length,
    budget,
    arithmetic,
};

struct SourceColumns {
    BrushInput brush;
    const I* ids;
    const double* xy;
    const double* phases;
    I reference_count;
};

struct LayerView {
    BrushOutput brush;
    const I* source_ids;
    I status;
};

struct Frame {
    std::unique_ptr<float[]> output;
    std::unique_ptr<I[]> parents, source_ids;
    std::vector<LayerView> layers;
    I active_layers = 0;
    I active_sources = 0;
    I active_rows = 0;
    I length_checks_refined = 0;
    I bytes = 0;
    double prepare_seconds = 0., paint_seconds = 0.;
};

struct FrameView {
    const LayerView* layers;
    I layer_count, active_layers, active_sources, active_rows, length_checks_refined, bytes;
    double prepare_seconds, paint_seconds;
};

class BrushFloatScope {
public:
    BrushFloatScope() noexcept {
        constexpr unsigned rounding = 0x6000;
        constexpr unsigned flush = 0x8040;
        constexpr unsigned exceptions = 0x1f80;
        if (std::fegetround() != FE_TONEAREST || (saved_ & rounding)
                || (saved_ & exceptions) != exceptions) return;
        changed = (saved_ & flush) != 0;
        if (changed) _mm_setcsr(saved_ & ~flush);
        usable = true;
    }

    ~BrushFloatScope() {
        if (changed) _mm_setcsr(saved_);
    }

    bool usable = false;
    bool changed = false;

private:
    const unsigned saved_ = _mm_getcsr();
};

bool zero_or_normal(double value, double minimum) noexcept {
    return value == 0. || std::abs(value) >= minimum;
}

bool source_columns_valid(const SourceColumns& input) noexcept {
    const auto& brush = input.brush;
    if (brush.sources < 1 || brush.sources > max_rows || !brush.projected || !brush.world ||
            !brush.widths || !brush.alphas || input.reference_count < 0 || input.reference_count > max_rows)
        return false;
    return brush.phases || !input.ids || !input.reference_count || (input.xy && input.phases);
}

I divisions(double length) noexcept {
    return std::max<I>(1, static_cast<I>(std::ceil(length/4.)));
}

bool same_output(double a, double b) noexcept {
    return static_cast<float>(a) == static_cast<float>(b) && divisions(a) == divisions(b);
}

bool prepare_length(const float* fragment, double& length, I& refined) noexcept {
    const double dx = static_cast<double>(fragment[3])-fragment[0];
    const double dy = static_cast<double>(fragment[4])-fragment[1];
    const double x2 = dx*dx, y2 = dy*dy;
    length = std::sqrt(x2+y2);
    if (!std::isfinite(length) || length > primitive_limit) return false;
    if (length == 0.) return true;
    // Same conservative norm-band contract as the pinned batched Python path.
    // F64 differences of finite F32 clip coordinates and their squares are normal.
    const auto band = (32.*epsilon)*length;
    const auto low = std::nextafter(length-band, -std::numeric_limits<double>::infinity());
    const auto high = std::nextafter(length+band, std::numeric_limits<double>::infinity());
    if (length >= 2.*float_tiny && high <= primitive_limit && same_output(low, high)) return true;
    ++refined;
    // The source's scalar two-coordinate dot can use either product as an FMA
    // addend. Accept only if all evaluation orders have the same emitted values.
    const auto first = std::sqrt(std::fma(dx, dx, y2));
    const auto second = std::sqrt(std::fma(dy, dy, x2));
    return first <= primitive_limit && second <= primitive_limit &&
           same_output(length, first) && same_output(length, second);
}

bool prepare_phase(const SourceColumns& request, I row, double* destination, bool restored_subnormals) noexcept {
    const auto phase_safe = [restored_subnormals](double value) {
        return std::isfinite(value) && (!restored_subnormals || zero_or_normal(value, safe_phase_extent));
    };
    if (request.brush.phases) {
        destination[0] = request.brush.phases[row*2];
        destination[1] = request.brush.phases[row*2+1];
        return phase_safe(destination[0]) && phase_safe(destination[1]);
    }
    const auto id = request.ids ? request.ids[row] : -1;
    if (id < 0) {
        destination[0] = 0.;
        destination[1] = 1.;
        return true;
    }
    if (id >= request.reference_count) return false;
    const auto* parent = request.xy + id*4;
    const auto* phase = request.phases + id*2;
    const auto* fragment = request.brush.projected + row*6;
    for (int k = 0; k < 4; ++k)
        if (!std::isfinite(parent[k]) || std::abs(parent[k]) > float_limit ||
                (restored_subnormals && !zero_or_normal(parent[k], float_tiny))) return false;
    if (!phase_safe(phase[0]) || !phase_safe(phase[1])) return false;

    const double dx = parent[2]-parent[0], dy = parent[3]-parent[1];
    for (const auto difference : {dx, dy}) {
        if (!zero_or_normal(difference, safe_phase_extent)) return false;
    }
    const double norm = dx*dx+dy*dy;
    const float sx = static_cast<float>(parent[0]), sy = static_cast<float>(parent[1]);
    const float ex = static_cast<float>(parent[2]), ey = static_cast<float>(parent[3]);
    for (int endpoint = 0; endpoint < 2; ++endpoint) {
        const float x = fragment[3*endpoint], y = fragment[3*endpoint+1];
        const bool at_start = x == sx && y == sy;
        const bool at_end = x == ex && y == ey;
        double q = norm != 0. ? std::clamp(((x-parent[0])*dx+(y-parent[1])*dy)/norm, 0., 1.) : 0.;
        if (at_start && !at_end) q = 0.;
        if (at_end && !at_start) q = 1.;
        destination[endpoint] = phase[0]+q*(phase[1]-phase[0]);
        if (!phase_safe(destination[endpoint])) return false;
    }
    return true;
}

struct Prepared {
    Preparation status = Preparation::ready;
    I start = 0, count = 0, refined = 0;
};

void prepare(const SourceColumns& request, Prepared& result, double* phases, double* lengths,
             I* segments, const Cancel* cancel) noexcept {
    // Each preparation lane inherits its own floating-point control. Restore
    // gradual underflow only inside this lane and only for qualified inputs.
    // The existing brush emitter still runs in the caller's original mode.
    const BrushFloatScope fp;
    if (!fp.usable) {
        result.status = Preparation::arithmetic;
        return;
    }
    for (I row = 0; row < request.brush.sources; ++row) {
        if ((row & 255) == 0 && stopped(cancel)) return;
        const auto* fragment = request.brush.projected + row*6;
        if (!std::isfinite(fragment[0]) || !std::isfinite(fragment[1]) ||
                !std::isfinite(fragment[3]) || !std::isfinite(fragment[4])) {
            result.status = Preparation::projection;
            return;
        }
        if (fp.changed && (!zero_or_normal(fragment[0], float_tiny) || !zero_or_normal(fragment[1], float_tiny)
                || !zero_or_normal(fragment[3], float_tiny) || !zero_or_normal(fragment[4], float_tiny))) {
            result.status = Preparation::arithmetic;
            return;
        }
        auto& length = lengths[result.start+row];
        if (!prepare_length(fragment, length, result.refined)
                || (fp.changed && !zero_or_normal(length, 2.*float_tiny))) {
            result.status = Preparation::length;
            return;
        }
        const auto steps = divisions(length);
        if (steps > max_rows-result.count) {
            result.status = Preparation::budget;
            return;
        }
        if (!prepare_phase(request, row, phases+2*(result.start+row), fp.changed)) {
            result.status = Preparation::reference;
            return;
        }
        segments[result.start+row] = steps;
        result.count += steps;
    }
}

class Arena {
public:
    Arena(Frame& frame, bool rgb, bool has_source_ids)
        : rows_(frame.active_rows) {
        const auto floats = rows_*(rgb ? 34 : 28);
        frame.output.reset(new float[floats]);
        frame.parents.reset(new I[rows_]);
        if (has_source_ids) frame.source_ids.reset(new I[rows_]);
        frame.bytes = floats*sizeof(float) + rows_*sizeof(I)*(has_source_ids ? 2 : 1)
                    + frame.layers.size()*sizeof(LayerView);

        auto* base = frame.output.get();
        projected_ = reserve(base, 6);
        world_ = reserve(base, 6);
        widths_ = reserve(base, 2);
        alphas_ = reserve(base, 2);
        rgb_ = reserve(base, rgb ? 6 : 0);
        records_ = reserve(base, 12);
        parents_ = frame.parents.get();
        source_ids_ = frame.source_ids.get();
    }

    LayerView take(I count, const SourceColumns& source) noexcept {
        const auto start = used_;
        used_ += count;
        return {{projected_+start*6, world_+start*6, widths_+start*2, alphas_+start*2,
                 source.brush.rgb ? rgb_+start*6 : nullptr, records_+start*12, parents_+start, count},
                source.ids ? source_ids_+start : nullptr, static_cast<I>(Preparation::ready)};
    }

private:
    float* reserve(float*& pointer, I columns) const noexcept {
        auto* result = pointer;
        pointer += rows_*columns;
        return result;
    }
    I rows_, used_ = 0;
    float *projected_, *world_, *widths_, *alphas_, *rgb_, *records_;
    I *parents_, *source_ids_;
};

}

extern "C" __declspec(dllexport) std::uint32_t toon_resident_brush_frame_abi() noexcept { return 1; }

extern "C" __declspec(dllexport) int toon_resident_brush_frame(
    const SourceColumns* input, I layer_count, const Cancel* cancel, Frame** result) noexcept {
    if (!result) return -1;
    *result = nullptr;
    if (!input || layer_count < 1 || layer_count > max_layers) return -1;
    try {
        const auto begin = std::chrono::steady_clock::now();
        std::vector<Prepared> prepared(layer_count);
        I sources = 0;
        for (I layer = 0; layer < layer_count; ++layer) {
            if (stopped(cancel)) return 1;
            if (!source_columns_valid(input[layer]) || input[layer].brush.sources > max_rows-sources) return -1;
            prepared[layer].start = sources;
            sources += input[layer].brush.sources;
        }
        std::unique_ptr<double[]> phases(new double[2*sources]), lengths(new double[sources]);
        std::unique_ptr<I[]> segments(new I[sources]);
        #pragma omp parallel for schedule(dynamic, 1) if(layer_count > 1 && sources >= 8192) num_threads(6)
        for (I layer = 0; layer < layer_count; ++layer)
            prepare(input[layer], prepared[layer], phases.get(), lengths.get(), segments.get(), cancel);
        if (stopped(cancel)) return 1;
        auto frame = std::make_unique<Frame>();
        frame->prepare_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
        frame->layers.resize(layer_count);
        bool rgb = false, ids = false;
        for (I layer = 0; layer < layer_count; ++layer) {
            auto& decision = prepared[layer];
            if (decision.status == Preparation::ready && decision.count > max_rows-frame->active_rows)
                decision.status = Preparation::budget;
            frame->layers[layer].status = static_cast<I>(decision.status);
            frame->length_checks_refined += decision.refined;
            if (decision.status != Preparation::ready) continue;
            rgb |= input[layer].brush.rgb != nullptr;
            ids |= input[layer].ids != nullptr;
            ++frame->active_layers;
            frame->active_sources += input[layer].brush.sources;
            frame->active_rows += decision.count;
        }
        if (frame->active_layers) {
            const auto paint_begin = std::chrono::steady_clock::now();
            Arena arena(*frame, rgb, ids);
            std::vector<BrushInput> paint_jobs;
            std::vector<BrushOutput> outputs;
            paint_jobs.reserve(frame->active_layers);
            outputs.reserve(frame->active_layers);
            for (I layer = 0; layer < layer_count; ++layer) {
                const auto& decision = prepared[layer];
                if (decision.status != Preparation::ready) continue;
                auto brush = input[layer].brush;
                brush.phases = phases.get()+2*decision.start;
                brush.lengths = lengths.get()+decision.start;
                brush.segments = segments.get()+decision.start;
                auto& view = frame->layers[layer];
                view = arena.take(decision.count, input[layer]);
                paint_jobs.push_back(brush);
                outputs.push_back(view.brush);
            }
            const auto status = toon_resident_brush_batch(paint_jobs.data(), outputs.data(), frame->active_layers, cancel);
            if (status) return status;
            for (I layer = 0; layer < layer_count; ++layer) {
                const auto& view = frame->layers[layer];
                if (!view.source_ids) continue;
                auto* target = frame->source_ids.get()+(view.brush.parents-frame->parents.get());
                const auto* original = input[layer].ids;
                for (I row = 0; row < view.brush.count; ++row) {
                    if ((row & 4095) == 0 && stopped(cancel)) return 1;
                    target[row] = original[view.brush.parents[row]];
                }
            }
            frame->paint_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now()-paint_begin).count();
        }
        if (stopped(cancel)) return 1;
        *result = frame.release();
        return 0;
    } catch (...) {
        return -2;
    }
}

extern "C" __declspec(dllexport) int toon_resident_brush_frame_read(const Frame* result, FrameView* view) noexcept {
    if (!result || !view) return -1;
    *view = {result->layers.data(), static_cast<I>(result->layers.size()), result->active_layers, result->active_sources,
             result->active_rows, result->length_checks_refined, result->bytes, result->prepare_seconds, result->paint_seconds};
    return 0;
}

extern "C" __declspec(dllexport) void toon_resident_brush_frame_release(Frame* result) noexcept {
    delete result;
}

// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <vector>

struct ExtraColumn { const float* data; int components; };
struct LineLayer {
    const float *projected, *world, *supports, *widths, *alpha, *sourceAlpha;
    const float *preclassified, *policy, *rgb, *constantColor, *matrixW;
    const ExtraColumn* extra;
    int extraCount, brush, first;
};
struct FrameLayer { LineLayer layer; int count; };

namespace {
bool valid(const LineLayer& l) noexcept {
    if (l.extraCount < 0 || l.extraCount > 64 ||
        !l.projected || !l.world || !l.supports || !l.widths ||
        !l.alpha || !l.sourceAlpha || !l.matrixW || (!l.rgb && !l.constantColor)) return false;
    for(int k=0;k<l.extraCount;++k)
        if(!l.extra || !l.extra[k].data || l.extra[k].components<1 || l.extra[k].components>4)return false;
    return true;
}

void pack_row(const LineLayer& l, int i, float* r) noexcept {
    for (int side=0; side<2; ++side) {
        const auto index=2*i+side;
        const float* p=l.world+3*index;
        std::copy_n(l.projected+3*index,3,r+4*side);
        std::copy_n(p,3,r+8+4*side);
        r[11+4*side]=p[0]*l.matrixW[0]+p[1]*l.matrixW[1]+p[2]*l.matrixW[2]+l.matrixW[3];
        r[16+side]=l.supports[index]; r[18+side]=l.widths[index]; r[20+side]=l.alpha[index];
        std::copy_n(l.rgb?l.rgb+3*index:l.constantColor,3,r+24+4*side);
    }
    r[3]=l.sourceAlpha[i]; r[7]=l.preclassified?l.preclassified[i]:0.f;
    r[22]=l.policy?l.policy[i]:-1.f; r[23]=l.brush?float(l.first+i):-1.f;
    for (int k=0; k<l.extraCount; ++k) {
        const auto& col=l.extra[k];
        std::copy_n(col.data+i*col.components,col.components,r+32+4*k);
    }
}
}

extern "C" __declspec(dllexport) int core_pack_layer(const LineLayer* layer,int count, float* rows) noexcept {
    if (!layer || !rows || count <= 0 || !valid(*layer)) return -1;
    const int stride = 4 * (8 + layer->extraCount);
    #pragma omp parallel for schedule(static) if(count>=8192) num_threads(6)
    for(int i=0;i<count;++i) pack_row(*layer, i, rows + stride*i);
    return 0;
}

extern "C" __declspec(dllexport) int core_pack_raster_frame(
        const FrameLayer* layers, int layer_count, int capacity, float* rows) noexcept {
    if (!layers || !rows || layer_count <= 0 || layer_count > 4096 || capacity <= 0 ||
        capacity > 1'048'576) return -1;
    try {
        std::vector<int> starts(static_cast<std::size_t>(layer_count) + 1);
        const int extras = layers[0].layer.extraCount;
        for (int i=0; i < layer_count; ++i) {
            const auto& layer = layers[i];
            if (!valid(layer.layer) || layer.layer.extraCount != extras ||
                layer.count <= 0 || layer.count > capacity - starts[i]) return -1;
            starts[i+1] = starts[i] + layer.count;
        }
        const int stride = 4 * (8 + extras);
        const int total = starts.back();
        constexpr int tile_rows = 1024;
        #pragma omp parallel for schedule(static) if(total >= 8192) num_threads(6)
        for (int begin=0; begin < total; begin+=tile_rows) {
            const int end = std::min(total, begin + tile_rows);
            int layer = static_cast<int>(std::upper_bound(starts.begin(), starts.end(), begin) - starts.begin()) - 1;
            for (int row = begin; row < end; ++row) {
                if (row == starts[layer+1]) ++layer;
                pack_row(layers[layer].layer, row - starts[layer], rows + stride*row);
            }
        }
        return 0;
    } catch (...) {
        return -2;
    }
}


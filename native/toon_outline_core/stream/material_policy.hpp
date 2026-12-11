// SPDX-License-Identifier: GPL-3.0-or-later
// Preserve first-seen policy IDs and ordered material overrides, then publish
// the material colour, width, opacity and visibility ID in one traversal.
#include <unordered_map>

namespace {
struct PolicyKey {
    std::int32_t left, right, mesh;
    std::uint16_t categories;
    bool operator==(const PolicyKey& other) const noexcept {
        return left==other.left && right==other.right && mesh==other.mesh && categories==other.categories;
    }
};
struct PolicyHash {
    std::size_t operator()(const PolicyKey& k) const noexcept {
        std::size_t h=static_cast<std::uint32_t>(k.mesh);
        h=(h*1000003)^static_cast<std::uint32_t>(k.left);
        h=(h*1000003)^static_cast<std::uint32_t>(k.right);
        return (h*1000003)^k.categories;
    }
};
struct PolicyInput {
    const void* supports;
    const std::int32_t* index;
    const std::int32_t* mesh;
    const std::uint16_t* categories;
    const float* widths;
    const float* alphas;
    I rows, stride, support_bytes;
};
struct PolicyOutput {
    const float* palette;
    const float* policy;
    const std::uint8_t* disabled;
    float* colors;
    float* ids;
    float* widths;
    float* alphas;
};
using ResolvePolicies=int (__cdecl*)(const std::int32_t*, I);
}

extern "C" __declspec(dllexport) int toon_layer_material_policy(const PolicyInput* in, PolicyOutput* out,
        ResolvePolicies resolve, const std::atomic<bool>* cancel, I* classes) noexcept {
    if (!in || !out || !resolve || !classes || in->rows<=0 || in->rows>2'000'000 || in->stride<=0 ||
        (in->support_bytes!=4 && in->support_bytes!=8)) return -1;
    auto support=[&](I i)->double {
        return in->support_bytes==4 ? static_cast<const float*>(in->supports)[i]
                                    : static_cast<const double*>(in->supports)[i];
    };
    try {
        std::unordered_map<PolicyKey,std::int32_t,PolicyHash> keys;
        std::vector<std::int32_t> first, owner(in->rows);
        for (I i=0;i<in->rows;++i) {
            if (!(i%256) && stopped_layer(cancel)) return -7;
            const double a=support(2*i), b=support(2*i+1);
            if (!(a>=0 && a<in->stride && a==std::trunc(a) &&
                  b>=0 && b<in->stride && b==std::trunc(b))) return -1;
            const auto a_id=static_cast<I>(a), b_id=static_cast<I>(b);
            const PolicyKey key{in->index[std::min(a_id,b_id)],in->index[std::max(a_id,b_id)],
                in->mesh ? in->mesh[i] : -1, in->categories ? in->categories[i] : std::uint16_t{0}};
            const auto index=static_cast<std::int32_t>(i);
            auto entry=keys.emplace(key,index);
            if (entry.second) first.push_back(index);
            owner[i]=entry.first->second;
        }
        if (stopped_layer(cancel)) return -7;
        if (!resolve(first.data(), first.size())) return -2;
        // The authored callback writes only palette/disabled/policy inputs.
        // Keep output private until all four columns are complete.
        for (I i=0;i<in->rows;++i) {
            if (!(i%256) && stopped_layer(cancel)) return -7;
            const auto k=owner[i];
            for (I endpoint=0;endpoint<2;++endpoint) {
                const auto at=i*2+endpoint;
                std::copy_n(out->palette+3*k,3,out->colors+at*3);
                out->widths[at]=out->disabled[k] ? 0.f : in->widths[at];
                out->alphas[at]=out->disabled[k] ? 0.f : in->alphas[at];
            }
            out->ids[i]=out->policy[k];
        }
        if (stopped_layer(cancel)) return -7;
        *classes=static_cast<I>(first.size());
        return 0;
    } catch (...) { return -3; }
}

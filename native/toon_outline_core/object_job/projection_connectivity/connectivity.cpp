// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <vector>

namespace {
using I=std::int64_t;
using Key=std::uint64_t;
using Index=std::uint32_t;
constexpr I vertices_limit=3'037'000'499;
constexpr I triangle_limit=1'048'576;

struct Entry {
    I vertices;
    I triangles;
    Key signature;
    std::vector<Index> corners;
    std::vector<Key> keys;
    std::vector<Index> inverse;
    std::vector<Index> counts;
    std::vector<std::int8_t> orientation;

    I size() const noexcept {
        return static_cast<I>(sizeof(*this) + sizeof(Index)*(corners.capacity()+inverse.capacity()+counts.capacity())
             + sizeof(Key)*keys.capacity()+orientation.capacity());
    }
};

struct Cache {
    explicit Cache(I byte_cap,I row_cap): byte_cap(byte_cap), row_cap(row_cap) {}
    const I byte_cap,row_cap;
    I retained=0;
    std::mutex mutex;
    std::list<std::shared_ptr<Entry>> entries;
};

struct Lease {
    std::shared_ptr<const Entry> entry;
};

struct Stats {
    I keys;
    I retained_bytes;
    I entry_bytes;
    I entries;
    I hit;
    I evicted;
};

inline Key mix(Key hash,Key value) noexcept {
    // Collisions only cost a full corner comparison; they confer no reuse.
    return (hash^value)*0x100000001b3ull;
}

template<class IndexIn>
bool signature(const IndexIn* data,I vertices,I triangle_count,Key& result) {
    result=mix(mix(0xcbf29ce484222325ull,vertices),triangle_count);
    for (I i=0;i<3*triangle_count;++i) {
        const auto value=data[i];
        if (value<0 || value>=vertices) return false;
        result=mix(result,static_cast<Key>(value));
    }
    return true;
}

template<class IndexIn>
bool equal(const Entry& entry,const IndexIn* data,I vertices,I triangles) {
    if (entry.vertices!=vertices || entry.triangles!=triangles) return false;
    return std::equal(entry.corners.begin(),entry.corners.end(),data,
        [](Index a,IndexIn b){return static_cast<Key>(a)==static_cast<Key>(b);});
}

struct EdgeOrdinal {
    Key key;
    Index slot;
};

void radix_sort(std::vector<EdgeOrdinal>& keys,Key maximum) {
    constexpr unsigned shift_width=11, bucket_count=1<<shift_width, mask=bucket_count-1;
    if (keys.size()<2048) {
        std::sort(keys.begin(),keys.end(),[](const auto& a,const auto& b){return a.key<b.key;});
        return;
    }
    std::vector<EdgeOrdinal> scratch(keys.size());
    for (unsigned shift=0;shift<64 && (maximum>>shift);shift+=shift_width) {
        std::array<Index,bucket_count> offsets{};
        for (const auto& item:keys) ++offsets[(item.key>>shift)&mask];
        Index next=0;
        for (auto& offset:offsets) {
            const auto count=offset;
            offset=next;
            next+=count;
        }
        for (const auto& item:keys) scratch[offsets[(item.key>>shift)&mask]++]=item;
        keys.swap(scratch);
    }
}

template<class IndexIn>
std::shared_ptr<Entry> build(const IndexIn* triangles,I vertices,I count,Key id) {
    auto result=std::make_shared<Entry>();
    result->vertices=vertices;
    result->triangles=count;
    result->signature=id;
    const auto corners=static_cast<Index>(count*3);
    result->corners.resize(corners);
    std::transform(triangles,triangles+corners,result->corners.begin(),[](IndexIn value){return static_cast<Index>(value);});
    result->inverse.resize(corners);
    result->orientation.resize(corners);
    std::vector<EdgeOrdinal> edges(corners);
    Key maximum=0;
    for (Index triangle=0;triangle<corners;triangle+=3) {
        for (Index side=0;side<3;++side) {
            const auto row=triangle+side;
            const auto a=result->corners[row],b=result->corners[triangle+(side+1)%3];
            result->orientation[row]=a<=b?1:-1;
            const auto key=static_cast<Key>(std::min(a,b))*static_cast<Key>(vertices)+std::max(a,b);
            edges[row]={key,row};
            maximum=std::max(maximum,key);
        }
    }
    radix_sort(edges,maximum);
    Index unique=0;
    Key prior=std::numeric_limits<Key>::max();
    for (const auto& candidate:edges) {
        if (candidate.key!=prior) {
            prior=candidate.key;
            ++unique;
        }
    }
    result->keys.resize(unique);
    result->counts.resize(unique);
    Index key_position=0;
    for (const auto& candidate:edges) {
        if (!result->counts[key_position]) result->keys[key_position]=candidate.key;
        else if (candidate.key!=result->keys[key_position]) result->keys[++key_position]=candidate.key;
        result->inverse[candidate.slot]=key_position;
        ++result->counts[key_position];
    }
    return result;
}

template<class IndexIn>
Lease* acquire(Cache& cache,const IndexIn* triangles,I vertices,I count,Stats& report) {
    auto borrowed=[&](auto found) -> Lease* {
        cache.entries.splice(cache.entries.begin(),cache.entries,found);
        const auto& data=cache.entries.front();
        report={static_cast<I>(data->keys.size()),cache.retained,data->size(),static_cast<I>(cache.entries.size()),1,0};
        return new Lease{data};
    };
    {
        std::lock_guard<std::mutex> guard(cache.mutex);
        // A byte-for-byte match against validated connectivity proves reuse.
        // Normal pose/view hits do not rerun the range check or hash pass.
        const auto found=std::find_if(cache.entries.begin(),cache.entries.end(),[&](const auto& entry) {
            return equal(*entry,triangles,vertices,count);
        });
        if (found!=cache.entries.end()) return borrowed(found);
    }
    Key id;
    if (!signature(triangles,vertices,count,id)) return nullptr;
    auto current=build(triangles,vertices,count,id);
    const auto bytes=current->size();
    std::lock_guard<std::mutex> guard(cache.mutex);
    const auto found=std::find_if(cache.entries.begin(),cache.entries.end(),[&](const auto& entry) {
        return entry->signature==id && equal(*entry,triangles,vertices,count);
    });
    if (found!=cache.entries.end()) return borrowed(found);
    I evicted=0;
    if (bytes<=cache.byte_cap) {
        while (!cache.entries.empty() && (cache.retained+bytes>cache.byte_cap ||
                                          static_cast<I>(cache.entries.size())>=cache.row_cap)) {
            cache.retained-=cache.entries.back()->size();
            cache.entries.pop_back();
            ++evicted;
        }
        cache.entries.push_front(current);
        cache.retained+=bytes;
    }
    report={static_cast<I>(current->keys.size()),cache.retained,bytes,static_cast<I>(cache.entries.size()),0,evicted};
    return new Lease{std::move(current)};
}
}

extern "C" __declspec(dllexport) std::uint32_t toon_object_connectivity_abi() noexcept { return 1; }

extern "C" __declspec(dllexport) void* toon_object_connectivity_open(I max_bytes,I max_entries) noexcept {
    if (max_bytes<=0 || max_bytes>256*1024*1024 || max_entries<=0 || max_entries>4096) return nullptr;
    try { return new Cache(max_bytes,max_entries); } catch (...) { return nullptr; }
}

extern "C" __declspec(dllexport) I toon_object_connectivity_clear(void* handle) noexcept {
    if (!handle) return 0;
    auto& cache=*static_cast<Cache*>(handle);
    std::lock_guard<std::mutex> guard(cache.mutex);
    const auto bytes=cache.retained;
    cache.retained=0;
    cache.entries.clear();
    return bytes;
}

extern "C" __declspec(dllexport) void toon_object_connectivity_close(void* handle) noexcept {
    delete static_cast<Cache*>(handle);
}

extern "C" __declspec(dllexport) void* toon_object_connectivity_acquire(
        void* handle,const void* triangles,I vertices,I count,I width,Stats* output) noexcept {
    if (!handle || !triangles || !output || vertices<=0 || vertices>vertices_limit || count<=0 || count>triangle_limit) return nullptr;
    auto& cache=*static_cast<Cache*>(handle);
    try {
        if (width==4) return acquire(cache,static_cast<const std::int32_t*>(triangles),vertices,count,*output);
        if (width==8) return acquire(cache,static_cast<const I*>(triangles),vertices,count,*output);
        return nullptr;
    } catch (...) { return nullptr; }
}

extern "C" __declspec(dllexport) int toon_object_connectivity_columns(
        void* handle,I unique,I corners,I* keys,I* inverse,I* counts,std::int8_t* sign) noexcept {
    if (!handle || !keys || !inverse || !counts || !sign) return 0;
    const auto& data=*static_cast<Lease*>(handle)->entry;
    if (unique!=static_cast<I>(data.keys.size()) || corners!=static_cast<I>(data.corners.size())) return 0;
    std::copy(data.keys.begin(),data.keys.end(),keys);
    std::copy(data.inverse.begin(),data.inverse.end(),inverse);
    std::copy(data.counts.begin(),data.counts.end(),counts);
    std::copy(data.orientation.begin(),data.orientation.end(),sign);
    return 1;
}

extern "C" __declspec(dllexport) void toon_object_connectivity_release(void* handle) noexcept {
    delete static_cast<Lease*>(handle);
}

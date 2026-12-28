// SPDX-License-Identifier: GPL-3.0-or-later
// Replaces coverage_job.cpp in the build while retaining its exports.
#include "../ortho_frame_job/primitives.hpp"
#include "../bulk_job/coverage/coverage_job.cpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>

namespace {
constexpr I page_spans=8192;
constexpr I page_pairs=128*1024;
constexpr I row_limit=250'000;

using Block = toon::outline::ortho::CoverageBlock;
using Scene = toon::outline::ortho::CoverageScene;
using SourceResult = toon::outline::ortho::CoverageSourceResult;
using FrameView = toon::outline::ortho::CoverageView;

std::mutex retained_mutex;
std::uint64_t retained_frames=0, retained_capacity=0;

struct Frame {
    std::vector<SourceResult> rows;
    std::vector<double> visible,hidden;
    std::vector<std::uint8_t> visible_category,hidden_category;
    std::vector<I> exact;
    ExactResidualStats exact_stats;
    I pages=0,raw_pairs=0,admitted_pairs=0,offscreen=0,hits=0,misses=0,cache_peak_bytes=0,cache_peak_entries=0,largest=0;

    I bytes() const noexcept {
        return static_cast<I>(rows.capacity()*sizeof(SourceResult)+sizeof(double)*(visible.capacity()+hidden.capacity())+
                             visible_category.capacity()+hidden_category.capacity()+exact.capacity()*sizeof(I));
    }

    FrameView view(I workers) const noexcept {
        return {rows.data(),visible.data(),hidden.data(),visible_category.data(),hidden_category.data(),exact.data(),
            static_cast<I>(rows.size()),static_cast<I>(visible_category.size()),static_cast<I>(hidden_category.size()),
            static_cast<I>(exact.size()),pages,raw_pairs,admitted_pairs,offscreen,hits,misses,cache_peak_bytes,
            cache_peak_entries,largest,workers,bytes(),1};
    }
};

struct Page {
    I block,first;
    CoverageInput in{};
    std::array<I,source_capacity> ordinals{},exact_zeros{},single_domains{};
    std::array<double,source_capacity*2> windows{};
    std::array<I,source_capacity+1> offsets{},visible_offsets{},hidden_offsets{};
    std::array<I,source_capacity*4> grid_metrics{};
    std::array<I,source_capacity*5> hidden_counts{};
    std::array<std::uint8_t,source_capacity> accepted{};
    std::vector<I> candidates;
    std::vector<double> visible,hidden;
    std::vector<std::uint8_t> vcategory,hcategory;
    CoverageOutput out{};
    ExactResidualStats exact_stats;
    bool done=false;
    std::unique_ptr<DispatchBF> bf;

    Page(I block,I first,const CoverageInput& input):block(block),first(first),in(input) {
        out.query.ordinals=ordinals.data(); out.query.windows=windows.data();
        out.query.offsets=offsets.data(); out.query.metrics=grid_metrics.data();
        out.visible_offsets=visible_offsets.data(); out.hidden_offsets=hidden_offsets.data();
        out.accepted=accepted.data(); out.hidden_counts=hidden_counts.data();
        out.exact_zeros=exact_zeros.data(); out.single_domains=single_domains.data();
        out.capacity=page_spans;
    }

    void allocate_output() {
        visible.resize(page_spans*2); hidden.resize(page_spans*2);
        vcategory.resize(page_spans); hcategory.resize(page_spans);
        out.visible_spans=visible.data(); out.hidden_spans=hidden.data();
        out.visible_categories=vcategory.data(); out.hidden_categories=hcategory.data();
    }

    void shrink_output() {
        const auto n=out.query.admitted;
        visible.resize(visible_offsets[n]*2); hidden.resize(hidden_offsets[n]*2);
        vcategory.resize(visible_offsets[n]); hcategory.resize(hidden_offsets[n]);
        vcategory.shrink_to_fit(); hcategory.shrink_to_fit();
        visible.shrink_to_fit(); hidden.shrink_to_fit();
    }
};

// The page kernel receives the CSR hits already produced in order by the
// frame coordinator. Numeric predicates and witness rules are the same as the
// previously validated page entry.
void solve_page(Page& page,bool use_exact,const std::atomic<bool>* cancel) {
    auto& in=page.in;
    auto& out=page.out;
    const I edges=out.query.admitted;
    if (!edges || !binary64_environment()) return;
    GeometryRows rows;
    const auto raw=page.candidates.size();
    rows.ids.reserve(raw); rows.lo.reserve(raw); rows.hi.reserve(raw); rows.g0.reserve(raw); rows.g1.reserve(raw);
    rows.front_lo.reserve(raw); rows.front_hi.reserve(raw); rows.front.reserve(raw); rows.projected_domains.reserve(raw);
    for (I i=0;i<edges;++i) {
        if (cancel && cancel->load(std::memory_order_relaxed)) return;
        cut_source(in,out,rows,i,use_exact?&page.exact_stats:nullptr,use_exact?cancel:nullptr);
    }
    const auto pairs=static_cast<I>(rows.ids.size());
    const auto capacity=std::min(in.limit,4*pairs+edges);
    std::vector<double> blocked(pairs*2),visible((pairs+edges)*2),back_lo(pairs),back_hi(pairs);
    std::vector<double> category_spans(capacity*2),hidden_spans(capacity*2);
    std::vector<std::uint8_t> back(pairs),category(capacity),hidden_labels(capacity);
    std::array<I,source_capacity+1> blockeds,visibles,categories,hiddens;
    std::array<I,source_capacity> singles;
    std::array<I,source_capacity*5> witnesses;
    std::array<std::uint8_t,source_capacity> failed,back_failed,certified,hidden_failed;
    const IntervalInput input{rows.starts.data(),rows.front_lo.data(),rows.front_hi.data(),rows.front.data(),
        page.windows.data(),rows.lo.data(),rows.hi.data(),rows.g0.data(),rows.g1.data(),rows.projected_domains.data(),
        rows.domains.data(),rows.local.data(),edges,pairs,in.limit};
    IntervalOutput output{blockeds.data(),visibles.data(),categories.data(),singles.data(),blocked.data(),visible.data(),
        back_lo.data(),back_hi.data(),category_spans.data(),failed.data(),back.data(),back_failed.data(),certified.data(),
        category.data(),capacity,0,0,0};
    const auto ok=toon_object_interval_job(&input,&output)&&compact_hidden(edges,pairs,in.triangles,in.objects,
        in.limit,capacity,rows.starts.data(),rows.ids.data(),rows.lo.data(),rows.hi.data(),rows.front_lo.data(),
        rows.front_hi.data(),rows.front.data(),rows.screen.data(),rows.domains.data(),rows.local.data(),
        in.triangle_domain,in.triangle_object,in.triangle_source,in.object_triangles,in.object_has_polygon,
        hiddens.data(),witnesses.data(),hidden_failed.data(),hidden_spans.data(),hidden_labels.data());
    if (!ok) { page.accepted.fill(0); return; }
    page.allocate_output();
    I v_used=0,h_used=0;
    for (I i=0;i<edges;++i) {
        const auto ordinal=out.query.ordinals[i];
        I v=v_used,h=h_used;
        const auto* u=in.source_window+ordinal*2;
        const auto* w=in.source_w+ordinal*2;
        const auto local=rows.local[i]!=0;
        const auto empty=visibles[i]==visibles[i+1];
        const bool result=out.accepted[i] && !failed[i] && !hidden_failed[i] && (local || empty || certified[i]) &&
            (local ? map_ranges(visible.data(),nullptr,1,visibles[i],visibles[i+1],u,w,v,page_spans,
                                out.visible_spans,out.visible_categories)
                   : map_ranges(category_spans.data(),category.data(),0,categories[i],categories[i+1],u,w,v,page_spans,
                                out.visible_spans,out.visible_categories)) &&
            map_ranges(hidden_spans.data(),hidden_labels.data(),0,hiddens[i],hiddens[i+1],u,w,h,page_spans,
                       out.hidden_spans,out.hidden_categories);
        out.accepted[i]=static_cast<std::uint8_t>(result);
        if (result) {
            v_used=v; h_used=h;
            page.single_domains[i]=singles[i];
            std::copy_n(witnesses.data()+5*i,5,page.hidden_counts.data()+5*i);
        }
        page.visible_offsets[i+1]=v_used; page.hidden_offsets[i+1]=h_used;
    }
    page.shrink_output();
}


static bool filter_bf(Page& page, const std::atomic<bool>* cancel,bool prefix=false) {
    auto& batch=*page.bf;
    if (!fp_environment() || (_mm_getcsr()&0xffc0)!=batch.control) return false;
    auto& selected=page.candidates;
    selected.reserve(8192);
    I left=page_pairs-batch.raw;
    if (!prefix && batch.count!=page.out.query.admitted) return false;
    for (I i=batch.scanned;i<batch.count;++i) {
        if (cancel && cancel->load(std::memory_order_relaxed)) return false;
        const auto& q=batch.queries[i];
        const auto lo=_mm_set_pd(q.y0,q.x0), hi=_mm_set_pd(q.y1,q.x1);
        I raw=0;
        for (I j=0;j<q.count;++j) {
            if (j && j%16384==0 && cancel && cancel->load(std::memory_order_relaxed)) return false;
            const I triangle=q.ids[j];
            const double* b=batch.bounds+4*triangle;
            const auto in0=_mm_cmple_pd(_mm_loadu_pd(b),hi);
            const auto in1=_mm_cmple_pd(lo,_mm_loadu_pd(b+2));
            if (_mm_movemask_pd(_mm_and_pd(in0,in1))!=3) continue;
            if (!left) return false;
            --left;
            ++raw;
            if (!support_match(batch.support+3*triangle,q.first,q.second)) selected.push_back(triangle);
        }
        page.grid_metrics[i*4]=raw;
        page.offsets[i+1]=static_cast<I>(selected.size());
    }
    batch.scanned=batch.count;
    batch.raw=page_pairs-left;
    if (prefix) return true;
    page.out.query.items=selected.data();
    batch.complete=true;
    return true;
}

class Workers {
public:
    explicit Workers(I count,const std::atomic<bool>* cancel,bool use_exact):cancelled_(cancel),use_exact_(use_exact) {
        try {
            for (I i=0;i<count;++i) threads_.emplace_back(&Workers::work,this);
        } catch (...) {
            close();
            throw;
        }
    }
    ~Workers() { close(); }

    void submit(std::shared_ptr<Page> page) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            pending_.push_back(std::move(page));
        }
        ready_.notify_one();
    }

    void wait(const Page& page) {
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock,[&]{return page.done;});
    }

private:
    void close() noexcept {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_=true;
            pending_.clear();
        }
        ready_.notify_all();
        for (auto& thread:threads_) if (thread.joinable()) thread.join();
    }

    void work() {
        while (true) {
            std::shared_ptr<Page> page;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                ready_.wait(lock,[&]{return closed_ || !pending_.empty();});
                if (closed_) return;
                page=std::move(pending_.front());
                pending_.pop_front();
            }
            if (!cancelled_ || !cancelled_->load(std::memory_order_relaxed)) {
                try { if (!page->bf || filter_bf(*page,cancelled_)) solve_page(*page,use_exact_,cancelled_); }
                catch (...) { page->accepted.fill(0); }
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                page->done=true;
            }
            done_.notify_one();
        }
    }

    const std::atomic<bool>* cancelled_;
    const bool use_exact_;
    bool closed_=false;
    std::mutex mutex_;
    std::condition_variable ready_,done_;
    std::deque<std::shared_ptr<Page>> pending_;
    std::vector<std::thread> threads_;
};

template<class T>
bool reserve_output(std::vector<T>& values,std::size_t extra,I& remaining) {
    const auto requested=values.size()+extra;
    if (requested<=values.capacity()) return true;
    const auto old=values.capacity();
    const auto permitted=old+static_cast<std::size_t>(remaining)/sizeof(T);
    if (requested>permitted) return false;
    values.reserve(std::min(permitted,std::max(requested,old*2)));
    const auto added=static_cast<I>((values.capacity()-old)*sizeof(T));
    remaining-=added;
    return remaining>=0;
}

bool append(Frame& frame,const Page& page,I limit) {
    frame.exact_stats.collect(page.exact_stats);
    std::size_t exact_count=0;
    for (I i=0;i<page.out.query.admitted;++i) {
        if (!page.accepted[i]) exact_count+=page.offsets[i+1]-page.offsets[i];
    }
    auto remaining=limit-frame.bytes();
    if (remaining<0 || !reserve_output(frame.visible,page.visible.size(),remaining) ||
        !reserve_output(frame.hidden,page.hidden.size(),remaining) ||
        !reserve_output(frame.visible_category,page.vcategory.size(),remaining) ||
        !reserve_output(frame.hidden_category,page.hcategory.size(),remaining) ||
        !reserve_output(frame.exact,exact_count,remaining)) return false;
    for (I i=0;i<page.out.query.admitted;++i) {
        SourceResult row{};
        row.block=page.block; row.index=page.first+page.ordinals[i];
        row.visible_first=static_cast<I>(frame.visible_category.size());
        row.hidden_first=static_cast<I>(frame.hidden_category.size());
        row.exact_first=static_cast<I>(frame.exact.size());
        if (page.accepted[i]) {
            const auto v0=page.visible_offsets[i],v1=page.visible_offsets[i+1];
            const auto h0=page.hidden_offsets[i],h1=page.hidden_offsets[i+1];
            frame.visible.insert(frame.visible.end(),page.visible.begin()+2*v0,page.visible.begin()+2*v1);
            frame.hidden.insert(frame.hidden.end(),page.hidden.begin()+2*h0,page.hidden.begin()+2*h1);
            frame.visible_category.insert(frame.visible_category.end(),page.vcategory.begin()+v0,page.vcategory.begin()+v1);
            frame.hidden_category.insert(frame.hidden_category.end(),page.hcategory.begin()+h0,page.hcategory.begin()+h1);
            row.single=page.single_domains[i]; row.zeros=page.exact_zeros[i]; row.accepted=1;
            std::copy_n(page.hidden_counts.data()+5*i,5,row.counts);
        } else {
            row.screen_first=page.windows[i*2]; row.screen_last=page.windows[i*2+1];
            frame.exact.insert(frame.exact.end(),page.candidates.begin()+page.offsets[i],page.candidates.begin()+page.offsets[i+1]);
        }
        row.visible_last=static_cast<I>(frame.visible_category.size());
        row.hidden_last=static_cast<I>(frame.hidden_category.size());
        row.exact_last=static_cast<I>(frame.exact.size());
        frame.rows.push_back(row);
    }
    return true;
}

CoverageInput input_for(const Scene& scene,const Block& block,I start,I remaining) {
    const auto count=std::min(source_capacity,block.count-start);
    GridSourceView grid{block.xy+4*start,block.pairs+2*start,count,block.offset,remaining,
                        scene.width,scene.height,scene.margin};
    return {grid,block.depth+2*start,block.window+2*start,block.clip_w+2*start,block.local+start,
        scene.triangle_xy,scene.triangle_depth,scene.triangle_vertices,scene.domain,scene.triangle_object,
        scene.triangle_source,scene.object_triangles,scene.object_has_polygon,scene.triangle_count,scene.object_count,
        block.domain,scene.piece_limit,scene.near_plane,scene.far_plane};
}


// Acquire all input storage and the cache before the pool. On every exit
// the pool joins all consumers before any bucket can be freed.
bool run_bf(const Scene& scene,const Block* blocks,I blocks_count,Frame& frame,I workers,
            const std::atomic<bool>* cancelled,bool use_exact) {
    auto is_cancelled=[&]{return cancelled && cancelled->load(std::memory_order_relaxed);};
    OwnerBF owner;
    auto grid=std::unique_ptr<void,decltype(&grid_close)>(grid_create(scene.grid_x,scene.grid_y,scene.item_count,
        scene.triangle_count,scene.cache_entries,scene.cache_bytes,scene.xmin,scene.ymin,scene.grid_px,scene.grid_starts,
        scene.grid_items,scene.grid_support,scene.grid_bounds),&grid_close);
    if (!grid) return false;
    static_cast<Grid*>(grid.get())->bf=&owner;
    Workers pool(workers,cancelled,use_exact);
    std::deque<std::shared_ptr<Page>> ordered;
    auto drain=[&]() {
        if (ordered.empty()) return false;
        auto page=std::move(ordered.front());
        ordered.pop_front();
        pool.wait(*page);
        if (is_cancelled() || !page->bf->complete) return false;
        owner.completed=page->bf->seq;
        const I rows=page->out.query.admitted;
        const I pairs=page->offsets[rows];
        if (pairs<0 || pairs>page_pairs) return false;
        frame.largest=std::max(frame.largest,pairs);
        frame.admitted_pairs+=pairs;
        for (I i=0;i<rows;++i) {
            const auto* row=page->grid_metrics.data()+4*i;
            frame.raw_pairs+=row[0];
            frame.hits+=row[1]; frame.misses+=!row[1];
            frame.cache_peak_bytes=std::max(frame.cache_peak_bytes,row[2]);
            frame.cache_peak_entries=std::max(frame.cache_peak_entries,row[3]);
        }
        return frame.raw_pairs<=scene.pair_limit && append(frame,*page,scene.byte_limit);
    };
    Page* filling=nullptr;
    owner.retire=[&](I last) {
        if (last==owner.active->seq) {
            // This bucket might also be borrowed by any earlier page. Retire
            // those consumers, then complete our own prefix before eviction.
            while (!ordered.empty()) if (!drain()) return false;
            return filling && filter_bf(*filling,cancelled,true);
        }
        while (owner.completed<last) if (!drain()) return false;
        return true;
    };
    const unsigned control=_mm_getcsr()&0xffc0;
    for (I block=0;block<blocks_count;++block) {
        const auto& source=blocks[block];
        for (I first=0;first<source.count;) {
            if (is_cancelled()) return false;
            // Each outstanding page has an explicit, disjoint pair allowance.
            while (ordered.size()>=static_cast<std::size_t>(2*workers) ||
                   (static_cast<I>(ordered.size())+1)*page_pairs>scene.pair_limit-frame.raw_pairs)
                if (!drain()) return false;
            auto page=std::make_shared<Page>(block,first,input_for(scene,source,first,page_pairs));
            page->bf=std::make_unique<DispatchBF>();
            auto& batch=*page->bf;
            batch.support=scene.grid_support;
            batch.bounds=scene.grid_bounds;
            batch.seq=++frame.pages;
            batch.control=control;
            auto& q=page->out.query;
            filling=page.get();
            owner.active=&batch;
            const bool ok=toon_grid_source_query(grid.get(),&page->in.grid,&q);
            owner.active=nullptr;
            filling=nullptr;
            if (!ok || q.status || q.consumed!=page->in.grid.count) return false;
            frame.offscreen+=q.consumed-q.admitted;
            first+=q.consumed;
            if (!q.admitted) continue;
            ordered.push_back(page);
            pool.submit(std::move(page));
        }
    }
    while (!ordered.empty()) if (!drain()) return false;
    return !is_cancelled() && frame.raw_pairs<=scene.pair_limit;
}

bool run(const Scene& scene,const Block* blocks,I blocks_count,Frame& frame,I workers,
         const std::atomic<bool>* cancelled,bool use_exact) {
    auto is_cancelled=[&]{return cancelled && cancelled->load(std::memory_order_relaxed);};
    auto grid=std::unique_ptr<void,decltype(&grid_close)>(grid_create(scene.grid_x,scene.grid_y,scene.item_count,
        scene.triangle_count,scene.cache_entries,scene.cache_bytes,scene.xmin,scene.ymin,scene.grid_px,scene.grid_starts,
        scene.grid_items,scene.grid_support,scene.grid_bounds),&grid_close);
    if (!grid) return false;
    Workers pool(workers,cancelled,use_exact);
    std::deque<std::shared_ptr<Page>> ordered;
    auto drain=[&]() {
        auto page=std::move(ordered.front());
        ordered.pop_front();
        pool.wait(*page);
        if (is_cancelled()) return false;
        return append(frame,*page,scene.byte_limit);
    };
    for (I block=0;block<blocks_count;++block) {
        const auto& source=blocks[block];
        for (I first=0;first<source.count;) {
            if (is_cancelled()) return false;
            if (ordered.size()>=static_cast<std::size_t>(2*workers) && !drain()) return false;
            auto page=std::make_shared<Page>(block,first,input_for(scene,source,first,scene.pair_limit-frame.raw_pairs));
            auto& source_output=page->out.query;
            if (!toon_grid_source_query(grid.get(),&page->in.grid,&source_output) ||
                !source_output.consumed || source_output.status>=2) return false;
            ++frame.pages;
            const auto rows=source_output.admitted;
            const auto pairs=page->offsets[rows];
            if (pairs<0 || pairs>page_pairs) return false;
            frame.largest=std::max(frame.largest,pairs);
            frame.admitted_pairs+=pairs;
            frame.offscreen+=source_output.consumed-rows;
            for (I i=0;i<rows;++i) {
                const auto* row=page->grid_metrics.data()+4*i;
                frame.raw_pairs+=row[0];
                frame.hits+=row[1]; frame.misses+=!row[1];
                frame.cache_peak_bytes=std::max(frame.cache_peak_bytes,row[2]);
                frame.cache_peak_entries=std::max(frame.cache_peak_entries,row[3]);
            }
            first+=source_output.consumed;
            if (!rows) continue;
            if (pairs) page->candidates.assign(source_output.items,source_output.items+pairs);
            source_output.items=page->candidates.data();
            ordered.push_back(page);
            pool.submit(std::move(page));
        }
    }
    while (!ordered.empty()) if (!drain()) return false;
    return frame.raw_pairs<=scene.pair_limit;
}
}

extern "C" __declspec(dllexport) std::uint32_t toon_object_frame_abi() noexcept { return 1; }


static void* submit_frame(const Scene* scene,const Block* blocks,I count,const std::atomic<bool>* cancel,
                          FrameView* output,ExactResidualStats* stats) noexcept {
    if (!output) return nullptr;
    *output={};
    if (stats) *stats={};
    if (cancel && cancel->load(std::memory_order_relaxed)) { output->status=-1; return nullptr; }
    if (!scene || !blocks || count<=0 || count>4096 || scene->pair_limit<=0 || scene->pair_limit>10'000'000 ||
        scene->piece_limit<=0 || scene->piece_limit>100'000 || scene->object_count<=0 || scene->triangle_count<0 ||
        scene->byte_limit<=0 || scene->byte_limit>128*1024*1024 || scene->workers<=0 || !binary64_environment()) return nullptr;
    try {
        const auto hardware=static_cast<I>(std::max(1u,std::thread::hardware_concurrency()));
        const auto workers=std::min({scene->workers,hardware,I{6}});
        I rows=0;
        for (I i=0;i<count;++i) {
            if (blocks[i].count<0 || blocks[i].count>row_limit-rows || blocks[i].domain<0 || blocks[i].domain>0x7fffffff)
                return nullptr;
            rows+=blocks[i].count;
        }
        if (rows>scene->byte_limit/static_cast<I>(sizeof(SourceResult))) return nullptr;
        auto frame=std::make_unique<Frame>();
        frame->rows.reserve(rows);

        bool ready_bf=false;
        if (true && workers>=2 && scene->pair_limit>=page_pairs && scene->cache_entries>=128 &&
                scene->cache_bytes>=1024*1024 && rows>=512 && (_mm_getcsr()&0x1f80)==0x1f80) {
            try {
                ready_bf=run_bf(*scene,blocks,count,*frame,workers,cancel,stats!=nullptr);
            } catch (...) { ready_bf=false; }
            if (cancel && cancel->load(std::memory_order_relaxed)) {output->status=-1;return nullptr;}

            if (!ready_bf) {
                // All page threads have retired. Discard, then repeat from empty state.
                frame.reset();
                frame=std::make_unique<Frame>();
                frame->rows.reserve(rows);
            }
        }

        if (!ready_bf && !run(*scene,blocks,count,*frame,workers,cancel,stats!=nullptr)) {
            output->status=cancel && cancel->load(std::memory_order_relaxed)?-1:0;
            return nullptr;
        }
        const auto view=frame->view(workers);
        {
            std::lock_guard<std::mutex> lock(retained_mutex);
            ++retained_frames;
            retained_capacity+=static_cast<std::uint64_t>(view.output_bytes);
        }
        *output=view;
        if (stats) *stats=frame->exact_stats;
        return frame.release();
    } catch (...) { return nullptr; }
}

extern "C" __declspec(dllexport) void* toon_object_frame_coverage(
        const Scene* scene,const Block* blocks,I count,const std::atomic<bool>* cancel,FrameView* output) noexcept {
    return submit_frame(scene,blocks,count,cancel,output,nullptr);
}

extern "C" __declspec(dllexport) void* toon_object_frame_coverage_exact(
        const Scene* scene,const Block* blocks,I count,const std::atomic<bool>* cancel,FrameView* output,
        ExactResidualStats* stats) noexcept {
    if (!stats) return nullptr;
    return submit_frame(scene,blocks,count,cancel,output,stats);
}

extern "C" __declspec(dllexport) void toon_object_frame_release(void* handle) noexcept {
    if (!handle) return;
    const auto frame=static_cast<Frame*>(handle);
    const auto bytes=static_cast<std::uint64_t>(frame->bytes());
    std::lock_guard<std::mutex> lock(retained_mutex);
    delete frame;
    --retained_frames;
    retained_capacity-=bytes;
}

extern "C" __declspec(dllexport) void toon_object_frame_retained(
        std::uint64_t* count,std::uint64_t* output_capacity_bytes) noexcept {
    std::lock_guard<std::mutex> lock(retained_mutex);
    if (count) *count=retained_frames;
    if (output_capacity_bytes) *output_capacity_bytes=retained_capacity;
}

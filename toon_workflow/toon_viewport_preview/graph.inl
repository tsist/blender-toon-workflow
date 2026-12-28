// SPDX-License-Identifier: GPL-3.0-or-later
// Only connectivity is persistent. Captured ranks use -1 for loose edges.
// A signed incident is stored as (triangle << 1) | reverse. No facing,
// normals, depth window, clipping or brush result survives into another view.
using Byte=std::uint8_t;
struct Program {
    std::array<I,9> shape{};
    std::vector<Byte> snapshot;
    std::vector<int> offsets, incidents, rank;
    std::vector<Byte> mapped, represented, duplicate, used;
    using Buffers=std::array<std::pair<const void*,size_t>,7>;
    static Buffers inputs(const MeshInput& m){
        return {{{m.captured,size_t(m.captured_count*2*m.captured_width)},
                 {m.original,size_t(m.original_count*2*m.original_width)},
                 {m.loop_edges,size_t(m.loop_count*m.loop_width)},
                 {m.keys,size_t(m.key_count*8)}, {m.counts,size_t(m.key_count*8)},
                 {m.inverse,size_t(m.triangles*24)}, {m.directions,size_t(m.triangles*3)}}};
    }
    static std::array<I,9> dims(const MeshInput& m){
        return {m.vertex_count,m.captured_count,m.original_count,m.loop_count,m.key_count,m.triangles,
                m.captured_width,m.original_width,m.loop_width};
    }
    size_t bytes() const {
        return snapshot.capacity()+4*(offsets.capacity()+incidents.capacity()+rank.capacity())+
               mapped.capacity()+represented.capacity()+duplicate.capacity()+used.capacity()+sizeof(Program);
    }
    bool matches(const MeshInput& m) const {
        if (dims(m)!=shape) return false;
        size_t offset=0;
        for(auto [p,n]:inputs(m)){
            if(cancelled() || std::memcmp(snapshot.data()+offset,p,n)!=0)return false;
            offset+=n;
        }
        return true;
    }
    bool build(const MeshInput& m) {
        const int E=int(m.key_count), C=int(m.captured_count), O=int(m.original_count);
        offsets.assign(E+1,0);
        for(int i=0;i<E;i++){
            if(m.keys[i]<0 || m.keys[i]/m.vertex_count>=m.vertex_count ||
               (i && m.keys[i]<=m.keys[i-1]) || m.counts[i]<1 || m.counts[i]>3*m.triangles)return false;
        }
        for(int j=0;j<3*m.triangles;j++){
            if(!(j%8192) && cancelled())return false;
            const I r=m.inverse[j];
            if(r<0 || r>=E || (m.directions[j]!=1 && m.directions[j]!=-1))return false;
            ++offsets[r+1];
        }
        for(int i=0;i<E;i++){
            if(offsets[i+1]!=m.counts[i])return false;
            offsets[i+1]+=offsets[i];
        }
        auto write=offsets;
        incidents.resize(3*m.triangles);
        for(int j=0;j<3*m.triangles;j++)
            incidents[write[m.inverse[j]]++]=2*(j/3)+(m.directions[j]<0);
        rank.assign(C,-1);
        mapped.assign(E,0); represented.assign(E,0); duplicate.assign(O,0); used.assign(O,0);
        std::vector<CapturedKey> rows(C);
        Key maximum=0;
        for(int j=0;j<C;j++){
            auto a=index_at(m.captured,m.captured_width,2*j);
            auto b=index_at(m.captured,m.captured_width,2*j+1);
            if(a<0 || b<0 || a>=m.vertex_count || b>=m.vertex_count)return false;
            if(j<O && (a!=index_at(m.original,m.original_width,2*j)||b!=index_at(m.original,m.original_width,2*j+1)))return false;
            auto key=Key(std::min(a,b)*m.vertex_count+std::max(a,b));
            maximum=std::max(key,maximum);
            rows[j]={key,std::uint32_t(j)};
        }
        if(!radix(rows,maximum))return false;
        for(int i=0,r=0;i<C;){
            if(cancelled())return false;
            Key k=rows[i].key;
            while(r<E && Key(m.keys[r])<k)++r;
            int first=-1;
            do {
                const int j=rows[i++].ordinal;
                if(j<O){
                    if(first>=0)duplicate[j]=duplicate[first]=1;
                    first=j;
                }
                if(r<E && Key(m.keys[r])==k){
                    rank[j]=r; mapped[r]=1;
                    if(j<O)represented[r]=1;
                }
            }while(i<C && rows[i].key==k);
        }
        for(int j=0;j<m.loop_count;j++){
            auto e=index_at(m.loop_edges,m.loop_width,j);
            if(e<0 || e>=O)return false;
            used[e]=1;
        }
        shape=dims(m);
        size_t size=0;
        for(auto [p,n]:inputs(m))size+=n;
        snapshot.resize(size);
        size_t offset=0;
        for(auto [p,n]:inputs(m)){
            std::memcpy(snapshot.data()+offset,p,n);offset+=n;
        }
        return !cancelled();
    }
};
std::mutex gate;
std::array<std::shared_ptr<const Program>,64> catalog;
std::atomic<I> replay{0};
size_t retained=0;
std::shared_ptr<const Program> acquire(const MeshInput& m,I slot){
    if(slot<0 || slot>=I(catalog.size()))return {};
    std::shared_ptr<const Program> prev;
    {std::lock_guard lock(gate);prev=catalog[slot];}
    if(prev && prev->matches(m)){
        replay.fetch_add(1,std::memory_order_relaxed);
        return prev;
    }
    if(cancelled())return {};
    auto next=std::make_shared<Program>();
    if(!next->build(m))return {};
    std::lock_guard lock(gate);
    auto& old=catalog[slot];
    const auto after=retained-(old?old->bytes():0)+next->bytes();
    if(after<=64*1024*1024){
        retained=after;
        old=next;
    }
    return next;
}

bool collect_one(const MeshInput& m,const Camera& c,MeshOutput& out,bool normal,I slot){
    auto owner=acquire(m,slot);
    if(!owner)return false;
    const auto& t=*owner;
    const int E=int(m.key_count);
    // A byte per triangle replaces five full-width scatter accumulators per edge.
    // Only count oriented supports when a candidate is actually emitted.
    std::vector<std::int8_t> sign(m.triangles);
    for(int i=0;i<m.triangles;i++){
        double f=m.facing[i];
        if(!std::isfinite(f)||m.valid[i]>1)return false;
        sign[i]=!m.valid[i]?2:(f>c.epsilon?1:f< -c.epsilon?-1:0);
        if(!sign[i])out.tangent_triangles.push_back(i);
    }
    for(int i=0;i<m.faces;i++){
        if(!std::isfinite(m.face_facing[i])||m.face_valid[i]>1)return false;
        if(m.face_valid[i] && std::abs(m.face_facing[i])<=c.epsilon)out.tangent_faces.push_back(i);
    }
    std::vector<Byte> silhouette(E),opened(E);
    for(int r=0;r<E;r++){
        if(!(r%4096)&&cancelled())return false;
        unsigned mask=0;
        for(int j=t.offsets[r];j<t.offsets[r+1];++j){
            int side=sign[t.incidents[j]>>1];
            mask|=side==2?0:side==1?1:2;
        }
        silhouette[r]=mask==3;
        opened[r]=m.counts[r]==1 && mask!=0;
        out.stats.silhouette+=silhouette[r];
        out.stats.opened+=c.include_open && opened[r];
        if((silhouette[r]||opened[r])&&!t.mapped[r])return false;
        if(m.counts[r]>2){
            out.nonmanifold_pairs.push_back(m.keys[r]/m.vertex_count);
            out.nonmanifold_pairs.push_back(m.keys[r]%m.vertex_count);
        }
    }
    auto emit=[&](int r,I a,I b,I ord){
        Side side;
        for(int j=t.offsets[r];j<t.offsets[r+1];j++){
            const auto ref=t.incidents[j];
            const int s=sign[ref>>1];
            if(s==2)++side.invalid;
            else if(!s)++side.tangent;
            else if((s>0)!=(bool(ref&1)))++side.positive;
            else ++side.negative;
        }
        return source_row(m,c,out,side,silhouette,r,a,b,ord,normal);
    };
    out.parent_masks.resize(m.captured_count);
    out.open_masks.resize(m.captured_count);
    for(int i=0;i<m.captured_count;i++){
        if(!(i%2048)&&cancelled())return false;
        const int r=t.rank[i];
        if(r>=0){
            out.parent_masks[i]=silhouette[r]||opened[r];
            out.open_masks[i]=opened[r]&&!silhouette[r];
        }
        if(i>=m.original_count)continue;
        if(t.duplicate[i])out.duplicates.push_back(i);
        if(!t.used[i])out.loose.push_back(i);
        if(r<0)continue;
        if(m.counts[r]>2)out.nonmanifold.push_back(i);
        if((silhouette[r]||(c.include_open && opened[r])) &&
           !emit(r,index_at(m.original,m.original_width,2*i),index_at(m.original,m.original_width,2*i+1),i))return false;
    }
    for(int r=0;r<E;r++){
        if(!(r%4096)&&cancelled())return false;
        if(!t.represented[r] && (silhouette[r]||(c.include_open&&opened[r])) &&
            !emit(r,m.keys[r]/m.vertex_count,m.keys[r]%m.vertex_count,-1))return false;
    }
    return !cancelled();
}

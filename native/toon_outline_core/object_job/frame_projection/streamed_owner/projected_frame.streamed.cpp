// SPDX-License-Identifier: GPL-3.0-or-later
// Orthographic occluder columns and ordered CSR for the existing Frame ABI.
#include "../../ortho_frame_job/primitives.hpp"
#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <emmintrin.h>
#include <limits>
#include <memory>
#include <vector>
#include <omp.h>

using I = std::int64_t;
using Checkpoint = int (__cdecl*)();
extern "C" I compact_grid_csr(I,I,I,I,const I*,const I*,const I*,const I*,const I*,I*,I*,I*,Checkpoint) noexcept;

namespace {
using Object = toon::outline::ortho::ProjectionObject;
using Camera = toon::outline::ortho::ProjectionCamera;
using View = toon::outline::ortho::ProjectionView;

struct Frame {
    std::vector<double> xy, depth, bounds;
    std::vector<I> vertices, starts, items;
    std::vector<std::int32_t> domain, object, source;
    I degenerates = 0;

    I bytes() const noexcept {
        return static_cast<I>((xy.capacity()+depth.capacity()+bounds.capacity())*sizeof(double)
            +(vertices.capacity()+starts.capacity()+items.capacity())*sizeof(I)
            +(domain.capacity()+object.capacity()+source.capacity())*sizeof(std::int32_t));
    }

    View view() const noexcept {
        return {xy.data(),depth.data(),bounds.data(),vertices.data(),starts.data(),items.data(),
                domain.data(),object.data(),source.data(),static_cast<I>(domain.size()),
                static_cast<I>(items.size()),degenerates,bytes()};
    }
};

thread_local const std::atomic<bool>* current_cancel = nullptr;

int __cdecl stopped() noexcept {
    return current_cancel && current_cancel->load(std::memory_order_relaxed);
}

struct StopScope {
    const std::atomic<bool>* previous;
    explicit StopScope(const std::atomic<bool>* token) noexcept :previous(current_cancel) { current_cancel=token; }
    ~StopScope() { current_cancel=previous; }
};

bool binary64_environment() noexcept {
    return std::fegetround()==FE_TONEAREST && !(_mm_getcsr() & 0xe040);
}

double project(double x,double y,double z,const double* mat) noexcept {
    return ((x*mat[0]+y*mat[1])+z*mat[2])+mat[3];
}

struct Screen {
    double x,y,z;
};

template<class Point>
bool project_points(const Object& mesh, const Camera& camera, Screen* screen) {
    const auto points = static_cast<const Point*>(mesh.points);
    const auto width=camera.width*.5, height=camera.height*.5;
    for (I point=0;point<mesh.point_count;++point) {
        if (!(point%1024) && stopped()) return false;
        const double x=points[3*point],y=points[3*point+1],z=points[3*point+2];
        const auto w=project(x,y,z,camera.mvp+12);
        if (!std::isfinite(w) || w==0.) return false;
        auto& projected=screen[point];
        projected={(project(x,y,z,camera.mvp)/w+1.)*width,
                   (project(x,y,z,camera.mvp+4)/w+1.)*height,-project(x,y,z,camera.view+8)};
        if (!(std::isfinite(projected.x) && std::isfinite(projected.y) && std::isfinite(projected.z))) return false;
    }
    return !stopped();
}

template<class Index>
bool scatter_triangles(const Object& mesh, const Screen* screen, I object, I first, I last, Frame& out) {
    const auto triangles = static_cast<const Index*>(mesh.triangles);
    constexpr auto limit=std::numeric_limits<double>::infinity();
    for (I row=0;row<mesh.triangle_count;++row) {
        if (!(row%1024) && stopped()) return false;
        if (!mesh.valid[row]) continue;
        if (first==last) return false;
        for (I k=0;k<3;++k) {
            const I vertex=triangles[3*row+k];
            if (vertex<0 || vertex>=mesh.point_count) return false;
            const auto p=screen[vertex];
            out.xy[6*first+2*k]=p.x;
            out.xy[6*first+2*k+1]=p.y;
            out.depth[3*first+k]=p.z;
            out.vertices[3*first+k]=mesh.offset+vertex;
        }
        const auto* xy=out.xy.data()+6*first;
        const auto x0=std::min({xy[0],xy[2],xy[4]}), x1=std::max({xy[0],xy[2],xy[4]});
        const auto y0=std::min({xy[1],xy[3],xy[5]}), y1=std::max({xy[1],xy[3],xy[5]});
        out.bounds[4*first]=std::nextafter(x0,-limit);
        out.bounds[4*first+1]=std::nextafter(y0,-limit);
        out.bounds[4*first+2]=std::nextafter(x1,limit);
        out.bounds[4*first+3]=std::nextafter(y1,limit);
        out.domain[first]=static_cast<std::int32_t>(mesh.domain);
        out.object[first]=static_cast<std::int32_t>(object);
        out.source[first]=static_cast<std::int32_t>(row);
        ++first;
    }
    return first==last && !stopped();
}

bool valid_camera_shape(const Camera* camera) noexcept {
    return camera && !(!camera->mvp || !camera->view ||
        !std::isfinite(camera->width) || !std::isfinite(camera->height) || camera->width<=0. || camera->height<=0. ||
        !(std::isfinite(camera->xmin) && std::isfinite(camera->xmax) && std::isfinite(camera->ymin) &&
          std::isfinite(camera->ymax) && std::isfinite(camera->pixel) && camera->pixel>0.) ||
        camera->nx<=0 || camera->ny<=0 || camera->nx>20'000'000/camera->ny || camera->reference_limit<=0 ||
        camera->reference_limit>20'000'000 || camera->byte_limit<=0 || camera->byte_limit>256*1024*1024 ||
        camera->workers<=0);
}

template<class Point,class Index>
bool project_mesh(const Object& mesh,const Camera& camera,I object,I first,I last,Frame& out) {
    std::vector<Screen> screen(mesh.point_count);
    return project_points<Point>(mesh, camera, screen.data())
        && scatter_triangles<Index>(mesh, screen.data(), object, first, last, out);
}

bool populate(const Object& mesh,const Camera& camera,I i,I first,I last,Frame& out) {
    if (mesh.point_width==4) {
        return mesh.triangle_width==4 ? project_mesh<float,std::int32_t>(mesh,camera,i,first,last,out) :
                                       project_mesh<float,I>(mesh,camera,i,first,last,out);
    }
    return mesh.triangle_width==4 ? project_mesh<double,std::int32_t>(mesh,camera,i,first,last,out) :
                                   project_mesh<double,I>(mesh,camera,i,first,last,out);
}

I cell(double point,double start,double pixel,I max) noexcept {
    const auto value=std::floor((point-start)/pixel);
    if (value<=0.) return 0;
    if (value>=static_cast<double>(max)) return max;
    return static_cast<I>(value);
}

bool ordered_grid(const Camera& c,Frame& out) {
    const auto cells=c.nx*c.ny;
    const auto rows=static_cast<I>(out.domain.size());
    const auto base=out.bytes()+8*(2*cells+1);
    // Five temporary scalar columns hold input to the same ordered C++ CSR
    // builder used by the indexed perspective lane.
    if (base+40*rows>c.byte_limit) return false;
    std::vector<I> selected,x0,x1,y0,y1;
    for (auto* column : {&selected,&x0,&x1,&y0,&y1}) column->reserve(rows);
    I references=0;
    for (I i=0;i<rows;++i) {
        if (!(i%2048) && stopped()) return false;
        const auto* bounds=out.bounds.data()+4*i;
        if (!(bounds[2]>=c.xmin && bounds[0]<=c.xmax && bounds[3]>=c.ymin && bounds[1]<=c.ymax)) continue;
        const auto left=cell(bounds[0],c.xmin,c.pixel,c.nx-1), right=cell(bounds[2],c.xmin,c.pixel,c.nx-1);
        const auto low=cell(bounds[1],c.ymin,c.pixel,c.ny-1), high=cell(bounds[3],c.ymin,c.pixel,c.ny-1);
        references+=(right-left+1)*(high-low+1);
        if (references>c.reference_limit || base+40*rows+8*references>c.byte_limit) return false;
        selected.push_back(i); x0.push_back(left); x1.push_back(right); y0.push_back(low); y1.push_back(high);
    }
    out.starts.resize(cells+1);
    out.items.resize(references);
    if (!references) return !stopped();
    std::vector<I> cursor(cells);
    return compact_grid_csr(static_cast<I>(selected.size()),c.nx,c.ny,references,selected.data(),x0.data(),x1.data(),
                            y0.data(),y1.data(),out.starts.data(),cursor.data(),out.items.data(),stopped)==references;
}

bool valid_mesh(const Object& mesh) noexcept {
    constexpr I limit=2'000'000;
    return mesh.points && mesh.triangles && mesh.valid && 0<=mesh.point_count && mesh.point_count<=limit &&
           0<=mesh.triangle_count && mesh.triangle_count<=limit &&
           (mesh.point_width==4 || mesh.point_width==8) && (mesh.triangle_width==4 || mesh.triangle_width==8) &&
           0<=mesh.offset && mesh.offset<=std::numeric_limits<I>::max()-mesh.point_count &&
           0<=mesh.domain && mesh.domain<=std::numeric_limits<std::int32_t>::max();
}
}

extern "C" __declspec(dllexport) std::uint32_t toon_projected_frame_abi() noexcept { return 1; }

extern "C" __declspec(dllexport) void* toon_projected_ortho_frame(
        const Object* objects,I count,const Camera* camera,const std::atomic<bool>* cancel,View* output,I* status) noexcept {
    if (!output || !status) return nullptr;
    *output={}; *status=0;
    StopScope main_stop(cancel);
    if (stopped()) { *status=-1; return nullptr; }
    if (!objects || !camera || count<=0 || count>4096 || !camera->mvp || !camera->view || !binary64_environment() ||
        !std::isfinite(camera->width) || !std::isfinite(camera->height) || camera->width<=0. || camera->height<=0. ||
        !(std::isfinite(camera->xmin) && std::isfinite(camera->xmax) && std::isfinite(camera->ymin) &&
          std::isfinite(camera->ymax) && std::isfinite(camera->pixel) && camera->pixel>0.) ||
        camera->nx<=0 || camera->ny<=0 || camera->nx>20'000'000/camera->ny || camera->reference_limit<=0 ||
        camera->reference_limit>20'000'000 || camera->byte_limit<=0 || camera->byte_limit>256*1024*1024 ||
        camera->workers<=0) return nullptr;
    try {
        std::vector<I> starts(count+1,0);
        I raw=0,total_points=0;
        for (I i=0;i<count;++i) {
            const auto& mesh=objects[i];
            if (!valid_mesh(mesh)) return nullptr;
            for (I row=0;row<mesh.triangle_count;++row) {
                if (!(row%2048) && stopped()) { *status=-1; return nullptr; }
                if (mesh.valid[row]>1) return nullptr;
                starts[i+1]+=mesh.valid[row];
            }
            starts[i+1]+=starts[i];
            raw+=mesh.triangle_count;
            total_points+=mesh.point_count;
            if (140*starts[i+1]+24*total_points>camera->byte_limit) return nullptr;
        }
        const auto rows=starts[count];
        auto frame=std::make_unique<Frame>();
        frame->xy.resize(6*rows); frame->depth.resize(3*rows);
        frame->bounds.resize(4*rows); frame->vertices.resize(3*rows);
        frame->domain.resize(rows); frame->object.resize(rows); frame->source.resize(rows);
        frame->degenerates=raw-rows;
        std::atomic<bool> failed{false};
        const auto workers=static_cast<int>(std::min<I>({count,camera->workers,8,omp_get_max_threads()}));
        #pragma omp parallel for schedule(dynamic,1) num_threads(workers) if(count>1)
        for (I i=0;i<count;++i) {
            if (failed.load(std::memory_order_relaxed)) continue;
            StopScope local_stop(cancel);
            try {
                if (stopped() || !binary64_environment() ||
                    !populate(objects[i],*camera,i,starts[i],starts[i+1],*frame))
                    failed.store(true,std::memory_order_relaxed);
            } catch (...) { failed.store(true,std::memory_order_relaxed); }
        }
        if (stopped()) { *status=-1; return nullptr; }
        if (failed.load(std::memory_order_relaxed) || !ordered_grid(*camera,*frame)) {
            if (stopped()) *status=-1;
            return nullptr;
        }
        if (stopped()) { *status=-1; return nullptr; }
        *output=frame->view(); *status=1;
        return frame.release();
    } catch (...) { return nullptr; }
}

extern "C" __declspec(dllexport) void toon_projected_frame_close(void* handle) noexcept {
    delete static_cast<Frame*>(handle);
}

#define TOON_STREAMED_PROJECTION_COMBINED
#include "owner.inl"

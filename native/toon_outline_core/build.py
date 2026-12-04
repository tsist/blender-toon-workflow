# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the Windows x64 outline library with the MSVC developer environment."""

import argparse
from pathlib import Path
from shutil import which
import subprocess


SOURCE = Path(__file__).resolve().parent
PRECISE = ("/fp:precise",)
STRICT = ("/fp:strict", "/W4", "/WX")
CHECKED = (*PRECISE, "/W4", "/WX")
PARALLEL = (*PRECISE, "/openmp")
PHASE = (*PARALLEL, "/LD")

# The order follows the Windows library's release link order.
UNITS = (
    ("geometry/native_exact_world/world_exact.cpp", STRICT, "world_exact"),
    ("geometry/native_exact_world/mesh_pipeline_scene/world_intersection_mesh_scene.cpp", CHECKED, "world_intersection_mesh_scene"),
    ("stream/frame_route/route_inputs.cpp", CHECKED, "route_inputs"),
    ("stream/frame_route/contact_frame.gather.cpp", (*CHECKED, "/LD"), "contact_frame.gather"),
    ("legacy/compact_projected.cpp", PHASE, "compact_projected"),
    ("object_job/projection_connectivity/connectivity.cpp", PHASE, "connectivity"),
    ("author_job/domain_input/domain_input.cpp", PHASE, "domain_input"),
    ("src/domain_phase.cpp", PHASE, "domain_phase"),
    ("object_job/source_stream/frame_columns/frame_columns.cpp", PHASE, "frame_columns"),
    ("object_job/frame_coverage/frame_coverage.cpp", PHASE, "frame_coverage"),
    ("object_job/source_stream/grid_stream.cpp", PHASE, "grid_stream"),
    ("object_job/interval_output/native_pack/interval_pack.cpp", PHASE, "interval_pack"),
    ("object_job/bulk_job/materialize.cpp", PHASE, "materialize"),
    ("capture_job/derived_columns/mesh_columns.cpp", PHASE, "mesh_columns"),
    ("capture_job/mesh_topology.cpp", PHASE, "mesh_topology"),
    ("object_job/perspective_frame_job/metadata.cpp", PHASE, "metadata"),
    ("legacy/native_chain.cpp", PHASE, "native_chain"),
    ("object_job/frame_projection/streamed_owner/ortho_frame_job.streamed.cpp", PARALLEL, "ortho_frame_job"),
    ("object_job/frame_projection/streamed_owner/projected_frame.streamed.cpp", PARALLEL, "projected_frame"),
    ("src/raster_records.cpp", PHASE, "raster_records"),
    ("stream/author_brush_frame/brush_frame.cpp", (*CHECKED, "/openmp"), "brush_frame"),
    ("author_job/native_route_job/route_job.cpp", PHASE, "route_job"),
    ("stream/style_stream.cpp", PHASE, "style_stream"),
    ("capture_job/deformation_stream/triangles.cpp", PHASE, "triangles"),
    ("visibility/visibility_core.cpp", PHASE, "visibility_core"),
    ("object_job/triangle_winding/winding.cpp", PHASE, "winding"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="A new directory for generated files")
    args = parser.parse_args()
    compiler, linker = which("cl.exe"), which("link.exe")
    if not (compiler and linker) or Path(compiler).parent.name.casefold() != "x64":
        parser.error("Run in an x64 Native Tools Command Prompt for Visual Studio")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    objects = []
    for source, flags, name in UNITS:
        obj = f"{name}.obj"
        subprocess.run(
            [compiler, "/nologo", "/std:c++17", "/O2", "/MD", "/EHsc", *flags, "/c", f"/Fo:{obj}",
             str(SOURCE / source)],
            check=True, cwd=output,
        )
        objects.append(obj)
    subprocess.run(
        [linker, "/nologo", "/DLL", "/MACHINE:X64", "/INCREMENTAL:NO", "/Brepro", "/OPT:REF",
         "/OUT:toon_outline_core.dll", *objects],
        check=True, cwd=output,
    )
    print(output / "toon_outline_core.dll")


if __name__ == "__main__":
    main()

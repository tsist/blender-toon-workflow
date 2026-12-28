# SPDX-License-Identifier: GPL-3.0-or-later
"""Build all three Windows x64 outline DLLs in a new output directory."""

import argparse
from pathlib import Path
import runpy
import shutil
import subprocess


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "toon_outline_core"
EXTENSION = HERE.parents[1] / "toon_workflow"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New build directory")
    parser.add_argument("--extension", type=Path, default=EXTENSION, help="Extension source root")
    args = parser.parse_args()
    compiler, linker = shutil.which("cl.exe"), shutil.which("link.exe")
    if not (compiler and linker) or Path(compiler).parent.name.casefold() != "x64":
        parser.error("Run in an x64 Native Tools Command Prompt for Visual Studio")
    preview = args.extension.resolve() / "toon_viewport_preview"
    units = runpy.run_path(str(BASE / "build.py"))["UNITS"]
    precise = ("/fp:precise",)
    units = (
        ("text_match_q.cpp", precise, "text_match_q"),
        *units,
        ("route_an.cpp", precise, "route_an"),
        ("interval_bh.cpp", precise, "interval_bh"),
        ("cells_ba.cpp", precise, "cells_ba"),
    )
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    src = output / "src"
    for tree in (BASE, HERE / "overrides"):
        for path in tree.rglob("*"):
            if path.is_file() and path.suffix in {".cpp", ".hpp", ".inl", ".h"}:
                dest = src / path.relative_to(tree)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)

    def run(*command):
        subprocess.run(command, cwd=output, check=True)

    objects = []
    for source, flags, name in units:
        obj = f"{name}.obj"
        run(compiler, "/nologo", "/std:c++17", "/O2", "/MD", "/EHsc", *flags,
            "/c", f"/Fo:{obj}", str(src / source))
        objects.append(obj)
    run(linker, "/nologo", "/DLL", "/MACHINE:X64", "/INCREMENTAL:NO", "/Brepro",
        "/OPT:REF", "/OUT:toon_outline_core.dll", *objects)
    for name, flags in (("stream_index", ()), ("tape", ("/openmp",))):
        run(compiler, "/nologo", "/EHsc", *flags, "/O2", "/std:c++17", "/MT",
            "/LD", "/Brepro", "/fp:precise", f"/Fo{name}.obj", str(preview / f"{name}.cpp"),
            "/link", "/INCREMENTAL:NO", "/Brepro", f"/IMPLIB:{name}.lib", f"/OUT:{name}.dll")
    print(output)


if __name__ == "__main__":
    main()

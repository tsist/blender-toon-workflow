# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the standalone native C API on Linux x86_64; never install or alter a bundle."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import platform
import shutil
import subprocess

from build import SOURCE, UNITS

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--cxx", default="g++")
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "amd64"):
        parser.error("Linux x86_64 is required")
    if not 1 <= args.jobs <= 16:
        parser.error("--jobs must be in 1..16")
    cxx = shutil.which(args.cxx)
    if not cxx:
        parser.error("GNU C++17 and OpenMP are required")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    def compile_unit(unit):
        source, flags, key = unit
        obj = out / (key + ".o")
        argv = [cxx, "-std=c++17", "-O2", "-fPIC", "-fvisibility=hidden",
                "-fno-fast-math", "-ffp-contract=off", "-frounding-math",
                "-include", str(SOURCE / "linux_exports.hpp")]
        if "/openmp" in flags:
            argv.append("-fopenmp")
        subprocess.run([*argv, "-c", str(SOURCE / source), "-o", str(obj)], check=True)
        return obj
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        objects = list(executor.map(compile_unit, UNITS))
    staged = out / ".libtoon_outline_core.so.partial"
    subprocess.run([cxx, "-shared", "-fopenmp", "-pthread", "-Wl,-z,defs",
                    "-Wl,-z,relro,-z,now", "-o", str(staged), *map(str,objects)], check=True)
    dest = out / "libtoon_outline_core.so"
    os.replace(staged, dest)
    print(dest)

if __name__ == "__main__":
    main()

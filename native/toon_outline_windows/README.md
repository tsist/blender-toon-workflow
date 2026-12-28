# Windows x64 outline libraries

From the repository root, use Python 3 in an x64 Native Tools Command Prompt
for Visual Studio with the Windows SDK and MSVC OpenMP support.

    python native\toon_outline_windows\build.py --output build\outline-win64

Choose a new directory outside the source trees. The script only builds files
in that directory. It does not install libraries or edit the extension.

* `toon_outline_core.dll` uses the source and compiler settings in
  `../toon_outline_core`. The build copies that source into a staging tree,
  replaces five files from `overrides/` and adds four translation units.
  `world_exact.cpp` uses strict floating point. The other units use precise
  floating point. The link order is given in `build.py`.
* `stream_index.dll` and `tape.dll` use the C++ and inline files in
  `toon_workflow/toon_viewport_preview/`. Use `--extension PATH` to select
  an alternate extension source root containing that directory.
* The x64 Visual C++ and MSVC OpenMP runtimes are required. The optional
  fast text comparison depends on Blender build `02f0899d78e3` on Windows
  x64. Preserve the guard in the extension when distributing this code.

MSVC can change internal names and code layout with the source path.
Compare the public exports and test rebuilt binaries before packaging.
Regenerate the distribution's integrity metadata if a library changes.

The standalone Linux C API continues to use the separate source tree and
build script under `../toon_outline_core`.

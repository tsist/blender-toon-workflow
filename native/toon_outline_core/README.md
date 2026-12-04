# Toon Outline Core

This tree contains the C++17 source for the Windows x64 outline library used
by Toon Workflow 1.0.1.

Run the build from an x64 Native Tools Command Prompt for Visual Studio with
Python 3, MSVC, the Windows SDK, and MSVC OpenMP support available.

    python native\toon_outline_core\build.py --output build\toon-outline

The output directory must be new. The build writes the DLL and intermediate
link files there. The exact geometry translation unit uses strict floating
point, and the remaining units use precise floating point. The x64 Visual
C++ runtime and the MSVC OpenMP runtime are required to load the DLL.

The extension ships a signed library and a manifest that records its hash.
The build does not install the DLL or update the manifest. MSVC can change
internal symbol names and link layout when the source directory changes.
Validate the rebuilt library and regenerate the bundle only for a new release.

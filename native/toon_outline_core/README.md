# Toon Outline Core

This tree contains the C++17 source for the Windows x64 outline library used
by Toon Workflow 1.0.1. For Windows 1.5.2, follow the
[Windows build instructions](../toon_outline_windows/README.md).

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

## Standalone Linux x86_64 C API

On Linux with GNU C++17, OpenMP, GNU binutils, and Python 3:

    python3 native/toon_outline_core/build_linux.py --output build/toon-linux --jobs 2
    python3 tests/linux_native_smoke.py build/toon-linux/libtoon_outline_core.so

The destination must be new. This compiles the same translation units as the
MSVC build. Fast math and floating-point contraction are disabled. The smoke
test checks all 129 names from the frozen 1.5.1 Windows export list, checks an actual indexed boundary walk, and checks cancellation.
It does not establish numerical or performance parity for all outline passes.

This is a source-build target for the C API only. It does not install an
extension or change the signed Windows bundle. Do not rename the ELF to a DLL
or insert it into that bundle. Enabling the full extension on Linux still
requires a supported package-lifetime guard and native loader; viewport and
Vulkan behavior are outside this test.

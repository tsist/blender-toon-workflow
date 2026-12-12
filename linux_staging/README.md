# Linux x64 staging: not an installable workbench release

This procedure is pinned to the original 1.0.1 source tree. The separate
candidate uses a locally compiled Linux outline engine and explicit loader
ownership. Linux releases remain **blocked**: the interactive add-on and its
worker assume that package files and their names stay protected during use.
The staging build preserves their registration guard. A successful build,
extension metadata check, describe command, or ELF test is not an enable pass.

Start from a separate checkout of [the reviewed 1.0.1 revision](https://github.com/tsist/blender-toon-workflow/tree/231ab231bf763817912d0335746336e537ffeef6) on the **qualified** toolchain. Check the revision before building. Keep the original validated inputs and all archive checks. The default branch now builds Windows 1.3.0 RC1, which cannot replace the pinned stock ZIP.

```sh
test "$(git rev-parse HEAD)" = 231ab231bf763817912d0335746336e537ffeef6 || exit 1
export PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d)
python build.py "$work/windows.zip"
python native/toon_outline_core/build_linux.py --output "$work/core" --jobs 2
python tests/linux_native_smoke.py "$work/core/libtoon_outline_core.so"
python linux_staging/build_candidate.py --stock-zip "$work/windows.zip" \
  --native "$work/core/libtoon_outline_core.so" --output "$work/linux-staging.zip"
export TOON_TEST_STOCK="$work/windows.zip" TOON_TEST_ELF="$work/core/libtoon_outline_core.so"
python -O tests/linux_staging/test_pack.py -v
export TOON_TEST_STAGE="$work/linux-staging.zip" TOON_TEST_EXTRACTED="$work/extract"
export TOON_TEST_OUTPUT="$work" TOON_TEST_PROFILE="$work/profile"
mkdir "$TOON_TEST_EXTRACTED"
unzip -q "$TOON_TEST_STAGE" -d "$TOON_TEST_EXTRACTED"
cc -fPIC -shared tests/linux_staging/loader_fixture.c -o "$work/loader_fixture.so"
python tests/linux_staging/verify_loader.py
python tests/linux_staging/verify_snapshot.py
```

Input bytes, the native library, and the staging output are explicitly
pinned. A different compiler, compression implementation or source revision
may require separate qualification. No command updates these pins; a
mismatch refuses to produce a new output. The Linux candidate carries an ELF
only; the original Windows ZIP remains a DLL-only, separate archive. This is
not evidence of broad distribution ABI compatibility. The observed ELF references
GLIBC_2.35 and CXXABI_1.3.15.

In a **fresh, disposable** Blender 5.3.0 profile (the reference build is
02f0899d78e3), repeat the component checks with
`BLENDER_USER_RESOURCES="$work/profile" "$BLENDER" -b -noaudio --factory-startup
--disable-autoexec --offline-mode --python-exit-code 7 --python <test-path>`.
NumPy is required for the borrowed-view checks. For
`tests/linux_staging/verify_activation_blocked.py`, set
`TOON_TEST_MODE=install`, then run again with `TOON_TEST_MODE=reopen`.
Both processes must refuse registration and retain the exact candidate bytes.
Do not use this negative test in a normal Blender profile.

The experimental `sealed_archive.ArchiveSnapshot` reads only members of this
pinned Linux archive. It copies bounded input to a non-executable memfd,
applies and checks irreversible kernel write/grow/shrink seals, then verifies
the sealed bytes. The qualification test replaces and removes the source test
copy, checks all 461 members, exercises denied kernel writes and size changes,
and checks the members again. This component requires Linux x86_64 with
non-executable memfd support and is **not connected to the production importer**.

For activation, supply an auditable, sealed package namespace to all consumers
(initial and lazy Python imports, data and native library loading, and disk
worker reopening). Alternatively, qualify a genuinely immutable deployment
with stable path ancestors in Blender and each worker. Prove the same
qualified identity survives registration, subsequent imports, resource use,
native lifetime, and independent process reopen. An advisory lock, a manifest
read from a mutable tree, or a read-only alias of writable storage is not
sufficient. Do not activate, loosen the guard, or infer a CEL/GPU/outline pass.

A separate [protected Linux workbench](workbench/README.md) is now available
for bounded background activation, native CPU chain and CEL authoring with
an independently reopened candidate. That entry does not make the staging ZIP
directly installable and does not qualify a desktop, GPU, or render route.

The protected workbench also qualifies CPU EPS output from a saved managed outline preset.

# Toon Workflow

Toon Workflow **1.5.2** improves outline visibility at steep angles and during viewport navigation. Camera line rendering now shares frame preparation work across line passes. Cel shading, line boil, layered rendering, 2D smears, speed lines and the older geometry smear remain available. It targets **Windows x64, Blender 5.3.0** (build `02f0899d78e3`). The [companion skill](skills/blender-toon-workflow/SKILL.md) and the extension live in this repository.

[二维拖影操作指南](toon_workflow/docs/SCREEN_SMEAR.md) · [角色动作审片、预设与命令示例](skills/blender-toon-workflow/references/smear-art-direction.md) · [手绘重描与旧版连姿](skills/blender-toon-workflow/references/line-boil.md)

## Build and install

From the repository root, use Python 3.12 or newer and a new output path.

```powershell
python -B build.py toon_workflow-1.5.2-windows-x64.zip
```

In an isolated Blender profile, use **Preferences → Extensions → Install from Disk** and choose the ZIP produced by `build.py`. GitHub's source archive contains the whole repository. The extension shares its ID with previous releases. It works in the UI without blenderctl.

The build verifies each file against [bundle.json](toon_workflow/bundle.json). The three Windows libraries and their runtime files are included. See the [Windows sources and build instructions](native/toon_outline_windows/README.md). The embedded motion archive contains the same twelve Python sources as the extension, with checked bytecode for the supported Blender Python runtime. Restart Blender after updating the extension to unload the previous libraries.

## Try a shot

1. Save a working copy of a short animated shot with a camera. Use EEVEE or Cycles, a single view, an uncropped frame and a perspective or orthographic camera. Check any file output nodes before rendering.
2. Open **3D 视图 → N 侧栏 → 三渲二 → 描边 → 二维拖影与速度线**. Use **预计算与审片 → 分析镜头** to check the frame range, camera, object roles and protected details. Keep adjoining hand and sleeve meshes together when restricting the selection.
3. Choose a look and click **一键套用整套**. The first pass captures motion. Compare the original and the result at the shot's frame rate. A still subject can produce a fully transparent layer.
4. Mix looks independently for the scene, characters and objects. Click **应用分区调整**. Valid motion data can be reused when changing the artwork. Keep the `motion_*` and `ink_*` directories and existing dependencies with the working copy.

| Look | Use |
| --- | --- |
| `CEL` | Short strokes that preserve the silhouette |
| `MANGA` | High-contrast hatching along the motion |
| `SAKUGA` | Character silhouette stretch along the visible path of a gesture |
| `NEON` | Colored speed lines with a short breakup |

The effect uses the current shot's visible surfaces and motion in the image plane. It leaves meshes, rigs and animation intact. Occlusion can shorten a stroke. Facial protection uses object and material names. Verify fast turns, a hand crossing the face and the first still frame. Reapply after changing animation, cameras or render inputs. F12 plays back the saved compositor sequences.

**描边 → 手绘重描** controls line boil independently. In preset mode choose **一键套用重描分区**. On a still pose, frames 1 and 2 share a drawing and frame 4 changes at the default cadence. **旧版连姿 · 几何拖影** retains the legacy bone-driven effect.

## Use with blenderctl 1.0.3

The GUI extension above runs independently. The commands in the companion guides use the pinned [1.5.1 bundle](https://github.com/tsist/blender-toon-workflow/tree/f4f98b62ba3e208bad2afbfb30652438c5207991). Keep that revision in its own directory for those commands. From a Git checkout of this repository, create a sibling directory with the expected files.

~~~powershell
git worktree add --detach ../blender-toon-workflow-1.5.1 f4f98b62ba3e208bad2afbfb30652438c5207991
~~~

Place [blenderctl 1.0.3](https://github.com/tsist/blenderctl) alongside the pinned directory. From the **blenderctl** directory in PowerShell 7, set `BLENDER_PATH` to the Blender executable and check both commands.

```powershell
$env:BLENDERCTL_TOON_1_5_1_BUNDLE = (Resolve-Path ../blender-toon-workflow-1.5.1/toon_workflow -ErrorAction Stop).Path
$env:PYTHONUTF8 = '1'
$opts = @('--blender', $env:BLENDER_PATH, '--edition', 'toon@1.5.1', 'toon-workflow')
& ./blenderctl.ps1 @opts describe --operation screen-smear --schema
& ./blenderctl.ps1 @opts describe --operation line-boil --schema
```

The CLI checks the public bundle fingerprint. [The full example](skills/blender-toon-workflow/references/smear-art-direction.md) covers shot analysis, precomputation, preview, preset exchange and optional FFmpeg comparison videos. Write operations require a new absolute `.blend` path and are checked in a second Blender process. Use the [original 1.3.0 checkout](https://github.com/tsist/blender-toon-workflow/tree/a0efa0a62e56e9e1797dc8fff92bf81bcfa074bf) and `--edition toon@1.3.0` for existing 1.3.0 jobs.

## Verification and compatibility

Windows regression checks compared viewport ink at 98 poses and views with the optimized viewport reference. Camera comparisons covered four-frame and seven-frame sequences, stills, 4K, orthographic projection and single- and three-layer EXR files. EXR comparisons use decoded pixels in each layer. Playback speed depends on scene complexity and available memory. These tests do not establish a minimum frame rate.

From this repository, run the tests in fresh Blender processes. The screen-smear test animates a temporary marker, compares decoded pixels, switches looks and checks protection, frame restoration and source integrity. Judge character motion separately on your own shot.

```powershell
& $env:BLENDER_PATH --background --factory-startup --offline-mode --disable-autoexec --python-exit-code 1 --python tests/windows_screen_smear.py
& $env:BLENDER_PATH --background --factory-startup --offline-mode --disable-autoexec --python-exit-code 1 --python tests/windows_line_boil.py
& $env:BLENDER_PATH --background --factory-startup --offline-mode --disable-autoexec --python-exit-code 1 --python tests/windows_outline_integration.py
```

Linux x86_64 retains the separately qualified [1.0.1 protected workbench](linux_staging/workbench/README.md). Its staging process requires the [original source revision](https://github.com/tsist/blender-toon-workflow/tree/231ab231bf763817912d0335746336e537ffeef6) and matching toolchain. The 1.5.2 Windows archive cannot be used for Linux staging.

The source is licensed under GPL-3.0-or-later. The build includes default style presets and interface artwork.

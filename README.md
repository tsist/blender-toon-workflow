# Toon Workflow

Toon Workflow provides cel shading, editable outlines and layered output for Blender. **1.3.0 RC1** targets **Windows x64, Blender 5.3.0** (build `02f0899d78e3`). It adds hand-drawn line boil and motion smears to the existing Toon workbench. Both the extension and the [companion skill](skills/blender-toon-workflow/SKILL.md) live in this repository.

## Try the extension

From the repository root, build a new ZIP with Python 3.12 or newer.

```powershell
python -B build.py toon_workflow-1.3.0-rc1.zip
```

Use **Preferences → Extensions → Install from Disk** in an isolated Blender profile. The extension shares its ID with earlier releases. The build verifies the file hashes in `toon_workflow/bundle.json`. The Windows native library, Python and Vulkan runtime are included. See the [native sources and build instructions](native/toon_outline_core/README.md).

In **描边 → 手绘重描**, enable the effect. In preset mode choose **一键套用重描分区**. On a still pose, compare frames 1, 2 and 4. At the default three-frame cadence the first two share a drawing and the fourth changes. Camera motion, geometry and occlusion still update on every frame. Curvature, pressure and timing are independent. Use group, object, material or vertex color controls to protect facial details. The adjacent **动作拖影** panel offers three motion presets.

See the [Chinese guide with examples](skills/blender-toon-workflow/references/line-boil.md) for hold intervals, shot restarts, loop length, strength keys and testing. Existing files start with line boil disabled.

## Use with blenderctl

Use a matching [blenderctl](https://github.com/tsist/blenderctl) checkout. With sibling repositories, run from the **blenderctl** directory and set `BLENDER_PATH` to the Blender executable.

```powershell
$env:BLENDERCTL_TOON_1_3_0_BUNDLE = (Resolve-Path ../blender-toon-workflow/toon_workflow).Path
& ./blenderctl.ps1 --blender $env:BLENDER_PATH --edition toon@1.3.0 toon-workflow describe --operation line-boil --schema
```

The CLI checks the public bundle fingerprint. Keep old jobs on their original edition. Use `line-boil --params request.json` for inspection. Edits require `--output` with an unused absolute .blend path and are checked in a second Blender process.

## Verification and compatibility

From this repository, run the Blender-side regression test with a fresh process.

```powershell
& $env:BLENDER_PATH --background --factory-startup --offline-mode --disable-autoexec --python-exit-code 1 --python tests/windows_line_boil.py
```

Linux x86_64 retains the separately qualified [1.0.1 protected workbench](linux_staging/workbench/README.md). Its staging process requires the [original source revision](https://github.com/tsist/blender-toon-workflow/tree/231ab231bf763817912d0335746336e537ffeef6) and matching toolchain. The 1.3.0 Windows archive cannot be used for Linux staging.

The source is licensed under GPL-3.0-or-later. The build includes default style presets and interface artwork.

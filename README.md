# Toon Workflow

Blender add-on for cel shading, real-time Blender 5.3 Eye-Through-Hair (眉眼透发), editable line rendering, and compound EEVEE output. Version **1.0.1** includes the unified `_ui_kit` workspace UI, dual-mode Blender 5.3 Eye-Through-Hair (`SINGLE_VL` real-time + `DUAL_VL` production isolation + Pencil+ 4 dual-channel 360° zero-bleed outline sync), and the refreshed companion skill. The installable ZIP contains project-authored Python source and configuration only. Example characters, project files, textures, and art references are omitted.

## Install

In Blender 5.3.0, choose **Edit → Preferences → Add-ons → Install from Disk** and enable **三渲二 · Toon Workflow**. The release was tested on Windows x64 build `02f0899d78e3` with a separate profile. Open a saved copy when using the upgrade action on an existing project.

Rebuild the release ZIP locally with `python build.py toon_workflow-1.0.1.zip`. The build verifies each source file against the package manifest (`bundle.json`, 317 files).

### New in 1.0.1 — Blender 5.3 Eye-Through-Hair (`eye_through_53.py`)

- **N-Panel 1-click setup**: `三渲二工作台 → 面部与影形` provides **一键添加 5.3 眉眼透发** plus a live viewport opacity slider and an advanced panel for mode switching (`SINGLE_VL` / `DUAL_VL`), custom feature/occluder selection, inspection, and lossless restore.
- **Public CLI**: `blenderctl.ps1 toon-workflow eye-through --params <request.json> [--output <out.blend>]` (`detect`, `inspect`, `quick-setup`, `apply`, `update-opacity`, `remove`) with automatic cold-reopen QA.
- See [toon_workflow/docs/EYE-THROUGH-HAIR-5.3.md](toon_workflow/docs/EYE-THROUGH-HAIR-5.3.md) for architecture details.

The technical qualification covers installation, cold startup, upgrade-copy and reopen, plus Beauty, Line and Combined from a generated fixture. The optional `toon_workflow_cli_v1` adapter uses an external compatible blenderctl core with explicit installation identity. The installable UI package can register without that optional host runner. Character style tuning and interactive Vulkan line output have separate qualification.

The source and embedded line modules are released under GPL-3.0-or-later. See the retained licence and line-engine attribution notices.

## Companion Skill

See [skills/blender-toon-workflow/SKILL.md](skills/blender-toon-workflow/SKILL.md) and [skills/blender-toon-workflow/references/blender53-anime-character-methodology.md](skills/blender-toon-workflow/references/blender53-anime-character-methodology.md) for the Blender 5.3 cel-shading, SDF face shadow, hair specular/rim, real-time Eye-Through-Hair, and 2D dual-channel line workflow guide.

# Toon Workflow

Toon Workflow provides cel shading, editable outline rendering, and layered output for Blender. Version 1.0.1 includes a Windows x64 native outline core for Blender 5.3.0 build `02f0899d78e3`, plus the Python and Vulkan runtime. The [native sources and build instructions](native/toon_outline_core/README.md) are included.

Build an extension ZIP with `python build.py toon_workflow-1.0.1.zip`. In Blender, use **Preferences → Extensions → Install from Disk**. The build verifies every distribution file against `toon_workflow/bundle.json`.

For the command-line workflow, use the matching [blenderctl checkout](https://github.com/tsist/blenderctl) and set `BLENDERCTL_TOON_BUNDLE` to the absolute path of this checkout's `toon_workflow` directory. The CLI checks the public bundle hash before use. The Windows x64 native library is included, and the public bundle has its own fingerprint.

On Linux x86_64, the [protected workbench](linux_staging/workbench/README.md) can inspect a saved scene's Toon author settings, author CEL materials and export CPU outline geometry on the pinned Blender 5.3.0 build.

See the [companion skill](skills/blender-toon-workflow/SKILL.md). The source is licensed under GPL-3.0-or-later. The release includes default style presets and interface artwork.

# Protected Linux workbench (Blender 5.3.0)

This source candidate adds a dedicated background entry for the exact Toon
1.0.1 or 1.5.1 Linux staging package. Do not install the staging ZIP directly from
Blender Preferences. The normal Windows ZIP, Windows protection, and old
jobs remain unchanged. This route is tested on Linux x86-64 with bubblewrap
and the pinned Blender build `02f0899d78e3`; it does not change host profiles.

Build the Linux staging ZIP using [the reviewed build](../README.md). Use an
absolute existing directory containing the selected `blender`. The original
ZIP and source .blend are read but never written. Use a new output directory
for every operation. Repository checks and job logs are local.

```sh
python3 -B linux_staging/launch_workbench.py check \
    --blender /absolute/Blender --stage /absolute/linux-staging.zip \
    --output /absolute/new-check
python3 -B linux_staging/launch_workbench.py apply \
    --blender /absolute/Blender --stage /absolute/linux-staging.zip \
    --source /absolute/saved.blend --sha256 EXPECTED_SOURCE_SHA256 \
    --object 'Named Mesh' --slot 0 --template 5c1b8a42-9c83-4e84-a217-9c1d310a5312 \
    --output /absolute/new-job
python3 -B linux_staging/launch_workbench.py inspect \
    --blender /absolute/Blender --stage /absolute/linux-staging.zip \
    --source /absolute/new-job/candidate.blend --sha256 CANDIDATE_SHA256_FROM_FIRST_RECEIPT \
    --object 'Named Mesh' --slot 0 --output /absolute/new-cold-inspect
```

To inspect saved Toon author settings, supply the scene and view layer explicitly.

```sh
python3 -B linux_staging/launch_workbench.py inspect-author \
    --blender /absolute/Blender --stage /absolute/linux-staging.zip \
    --source /absolute/saved.blend --sha256 EXPECTED_SOURCE_SHA256 \
    --scene Scene --view-layer ViewLayer --output /absolute/new-inspection
```

The worker opens a sealed copy of the self-contained source, reads the saved
author controls, and writes `toon-author.json` and `toon-workflow-report.json`.
The launcher rereads the source and both outputs and verifies the canonical
author fingerprint before writing the final `workbench.json` receipt. Use this
entry point for protected Linux author inspection. External assets and historical
geometry-backed Toon state require a separate workflow.

For 1.5.1 the expected Linux ZIP is
`35675d537aba0f056f1db234d72fce3778cf4e932d361593cdb4c8a402332474`
(486 members). The worker validates the registered edition and reports the loaded version.

The protected workbench can also author the shipped fast outline preset and
read it back as EPS from a separately reopened candidate:

```sh
python3 -B linux_staging/launch_workbench.py outline-apply \
    --blender /absolute/Blender --stage /absolute/linux-staging.zip \
    --source /absolute/saved.blend --sha256 EXPECTED_SOURCE_SHA256 \
    --output /absolute/new-outline-job
python3 -B linux_staging/launch_workbench.py vector-export \
    --blender /absolute/Blender --stage /absolute/linux-staging.zip \
    --source /absolute/new-outline-job/candidate.blend --sha256 CANDIDATE_SHA256_FROM_RECEIPT \
    --output /absolute/new-vector-job
```

The EPS worker uses the CPU vector exporter and a fresh private output definition.
The Linux overlay also makes legal empty vector input layers contribute no extrema.
A geometry test verifies both original silhouettes after a cold reopen, then
moves one synthetic mesh and verifies that only its silhouette moves.

`check` registers the workbench and native Pencil owner, checks the CPU chain
and cancellation, and disables the add-on. `apply` edits one existing used
material slot using a bundled preset on a trusted, self-contained EEVEE
source (up to 128 MiB), saves a non-overwriting candidate and records its
SHA. `inspect` independently opens a saved source and verifies existing
managed-slot evidence. Both use the normal workbench registration seam.

The copy populated by sealed descriptors resides in private tmpfs mounts in
a dedicated mount/PID namespace. The package and its ancestors below the
private home are read-only, with a separate disposable config mount. A
writable package, symlink, alternate filesystem alias or mount inside the
package is rejected; no system-wide mount or preference is changed. Shader
and outline imports continue to read the verified package through their
normal paths. The project is an independent sealed copy. Logs and the
candidate are confined to a new private job directory. Blender starts with
auto-execution disabled and offline mode; this does not claim a host network
namespace, or permit use of untrusted Blender files.

No native graphic viewport, GPU path, joint render,
or arbitrary extension action is proven by this route. The six commands above describe the supported operations. A working standalone ELF or complete
panel registration is not proof of those other behaviors. Keep prior accepted
output untouched until a new production workflow is qualified.

Run the fixture smoke (it creates its own source and does not render):

```sh
python3 -B tests/linux_workbench/smoke.py \
    --blender /absolute/Blender --stage /absolute/linux-staging.zip \
    --output /absolute/new-proof
```

Run the saved-author inspection fixture separately with a fresh output directory.

```sh
python3 -B tests/linux_source_inspect.py \
    --blender /absolute/Blender --stage /absolute/linux-staging.zip \
    --output /absolute/new-author-proof
```

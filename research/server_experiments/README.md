# Versioned server experiments (2026-10-15)

This is a **source archive**, not a directory of ready-to-run local jobs.
Original server experiment directories remain untouched, including running jobs.

## Contents and provenance

`inventory.json` records each original absolute path, its SHA-256 and the archived
file SHA-256. `snapshots/` retains train/evaluate/preflight/controller code, frozen
model dependencies, configuration, selected plans and reports. Newline normalization
is explicitly represented by the two hashes. Official OIDN training code retains
its copyright headers; see `OIDN-LICENSE.txt` (Apache-2.0).

Data, scene assets, checkpoints, CUDA binaries, environments, caches, live approval
files and scheduler state are excluded. Old absolute paths are provenance: they
are not permission to write to those paths on a different machine.

## Safe local workflow

1. Verify with `python tools/server_experiment_archive.py verify`.
2. Use `list` to locate experiment IDs and their original entry points.
3. Read the exact configuration and frozen imports for the desired checkpoint.
4. Export to a **new** directory with `export NAME DEST`. Optional `--map OLD=NEW`
   remaps literal path prefixes in the exported copy only. Supply mappings for
   data, cache, weights, Python, inter-experiment dependencies and output roots.
5. Review `relocation-report.json`, remaining `/data*/syq` references, GPU UUIDs,
   and Unix-only scheduling. Re-run preflight and create fresh approvals before
   training. Historical code hashes/approvals must NOT be silently re-certified.

Export never launches a process or installs a cron job. It is code/config migration,
not training resume. Do not point an exported job at an old output directory.
An experiment may depend on another snapshot: export those together and configure
their paths. Arbitrary historical controllers are not made cross-platform by export.

## Model integration

On the stereo branch, `stereo_oidn.server_models.build_server_model` exposes
mono-ft, PA, C, PA-V/W/VW, SCF, WC and DC6 from repository code without importing
external experiment directories. It takes explicit official weights; random init
is opt-in. Geometry contracts differ by family and are not silently converted.
The old ABC CLI is intentionally not relabelled as the official six-model trainer.

Frozen snapshots are retained separately because their numerical implementations
and checkpoint wrapper keys are part of the experiment identity. For exact old
checkpoint reproduction use the matching snapshot, not an assumed latest model.

The residual branch retains its official Residual Experts adapter and official
single-view training dependencies under the corresponding versioned snapshots.

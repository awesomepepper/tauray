# PT/ReSTIR corrected-data regeneration, 2026-09-14

Only Vulkan device 0 / NVIDIA RTX A6000 UUID
`GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6` is selected.
Python: `/data2/syq/envs/stereo-oidn/bin/python` (3.12.14).
No training job or model checkpoint is changed.

The runtime is a frozen copy of the modified server source, shaders, presets,
Python pipeline, tests, renderer and metrics executable. `provenance.json`,
`runtime-sha256.json`, `working-tree.patch` and the original fix audits record
the effective dirty-tree version; HEAD alone does not identify this build.
The original repository is not modified by this regeneration.

## Execution

Persistent session: `stereo-regenerate-single-20260914`.
Coordinator command (already started; do not launch a duplicate):

```bash
/data2/syq/envs/stereo-oidn/bin/python -u -B \
  /data2/syq/stereo-oidn-quest3-d1-small-v1/regeneration-20260914/regenerate.py \
  --resume-preflight-audit
```

Output is appended to `pipeline.log` in this directory. Stage commands are in
`commands.jsonl`, individual logs in `<stage>.log`, live state in `status.json`.
This resume flag reuses completed preflight captures, verifies the frozen runtime
and old dataset identity, reruns image/raw audits, then starts formal capture.
It refuses to overwrite an existing new formal capture root. It is NOT a general
resume command for an interrupted formal capture. Inspect failures before restart.

The initial audit stopped on background albedo NaNs. The original coordinator
and failure state are retained as `*.before-background-audit-fix.*`.
`test_background_audit.py` exercises 11 positive/negative cases. The corrected
rule allows albedo NaN only where depth is exactly 1 and BOTH uint32 surface
keys are 0xffffffff. Background infinity, foreground NaN, and nonfinite values
in every other AOV/reference still fail. The audit records allowed background
counts and checks file hashes. It does not rewrite RAW/EXR files; the unchanged
preprocessor converts the allowed NaN background albedo to zero in NPZ.

Sequence: PT seed regression (already passed) -> compatibility and PT/ReSTIR
GPU regressions -> all 160 states low-resolution preflight -> image-statistics
and raw/AOV finiteness gates -> formal capture -> reference convergence and
raw/AOV finiteness gates -> replacement NPZ preprocessing -> all 960 archive
hashes and sample/split/reuse count verification -> publish dataset manifest.
Preflight release is automatic, not a claimed human visual review. Contact
sheets are retained under `preflight-audit/reference_contacts` for inspection.
Any exception blocks subsequent steps. Active subprocess stages stop if a
relevant data disk has less than 20 GiB available. This is not a disk reservation.

## Unchanged formal data definition

10 scene families, 16 poses each, no classroom. 1680 x 1760, 16 warmup frames,
one measured frame. Reuse-off and reuse-on each have seeds 330001 and 330002:
640 samples total (train 320 / validation 128 / test 192).
Noisy: stereo-restir-v2.1, hybrid-shift, sobol-z3.
Reference: path-tracer, uniform-random, independent seeds 940001 and 940002,
4096 -> 8192 -> 16384 spp per seed with the existing convergence thresholds.
Preflight uses 168 x 176 and 64 spp reference, not the previous 1 spp preflight.

Config: `renderer-formal-single-gpu.json`. Old configs remain unchanged.
The formal RAW root is
`/data2/syq/stereo-oidn-quest3-d1-small-v1/formal-capture-single-gpu-fixed-20260914`.
The runtime and config are disjoint from every prior capture cache.

## Replacement and storage policy

Only data1/data2/data3 under syq are used. No NAS or /ssd output.
`previous-metadata/` retains old configs, replays, manifests and logs, NOT a
recoverable copy of every old image/NPZ.

After preflight passes, the old dataset manifest is renamed to
`dataset_manifest.INVALID-pre-pt-restir-fix.json` and a regeneration marker is
created. Do not use that old manifest for training. Old payloads are retained
through new RAW capture and its quality gates.

Only after new RAW passes will the following exact old payload directories be
removed (not recoverable from this metadata-only backup):

- `/data2/syq/stereo-oidn-quest3-d1-small-v1/formal-capture-dual-gpu-linux-v1`
- `/data1/syq/stereo-oidn-quest3-d1-small-v1/dataset-samples-linux-v1`
- `/data3/syq/stereo-oidn-quest3-d1-small-v1/dataset-linux-v1/geometry`
- `/data3/syq/stereo-oidn-quest3-d1-small-v1/dataset-linux-v1/static`

NPZ samples are recreated in the same data1 directory. Geometry/static NPZ stay
on data3. The existing data2 dataset directory symlink and data3 samples symlink
are retained, so successful publication restores the original dataset entry:

`/data2/syq/stereo-oidn-quest3-d1-small-v1/dataset-linux-v1/dataset_manifest.json`

Reference states that exhaust the existing SPP budget without passing block
NPZ publication. Thresholds will not be silently relaxed. See
`formal-raw-quality.json` and `status.json` if the job stops.
New data will require model retraining separately; previously trained weights
remain unchanged and still derive from the old corpus.

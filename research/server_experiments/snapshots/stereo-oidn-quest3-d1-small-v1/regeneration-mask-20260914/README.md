# MASK-fixed Rig regeneration — 2026-09-14

This supersedes `regeneration-20260914`. Its coordinator and capture process
group were terminated at the user's request. Never restart that old job.

New runtime: MASK patch source `96e123f`, dirty server HEAD `4016834`.
Renderer SHA-256: `372aa4e431fd6ac9895df234b09346388f454c704ff0f9ae17a8fe4345196713`.
The binary and all shaders match the build already tested in
`/data2/syq/validation/mask-validation-20260914-qj0bvaz1` (81 MASK, 22 seed,
33 PT/ReSTIR, 4 compatibility render cases plus Rig smoke). Source, shaders,
tools, Python modules, replay inputs and executable are frozen here. Original
repository, model checkpoints and the separate residual-experts task are untouched.
Provenance and old-data metadata backups are in `preparation.json`,
`runtime-sha256.json`, `working-tree.patch`, and `previous-metadata/`.

GPU: physical GPU 0 (`GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6`, PCI D5:00.0),
with `--devices=0` and process-local Vulkan selection. GPU 1 is not used.
Python: `/data2/syq/envs/stereo-oidn/bin/python` (3.12).

Entry point (not a generic resume command; do not launch duplicates):

```bash
/data2/syq/envs/stereo-oidn/bin/python -u -B \
 /data2/syq/stereo-oidn-quest3-d1-small-v1/regeneration-mask-20260914/run_mask_regeneration.py
```

Persistent session: `stereo-mask-regenerate-gpu0-20260914`.
Live status: `status.json`; overall log: `pipeline.log`; per-stage logs:
`mask-gpu0-guides.log`, `preflight-capture.log`, `formal-capture.log`, etc.
`commands.jsonl` records subprocess commands. An exclusive lock blocks duplicate
coordinators. Inspect any failure before restarting.

Sequence: verify snapshot -> 11 background-audit tests -> GPU 0 MASK guide smoke
-> delete superseded RAW payloads -> NEW 160-state preflight -> image/hash/AOV
audit -> NEW preflight NPZ and full finite/hash checks -> NEW formal reference
and noisy capture -> convergence/raw quality gates -> replace old NPZ -> full
archive hash and float-finiteness verification -> publish original dataset path.
No old rendered image, reference, AOV, or prepared cache is reused.

Corpus is unchanged: 10 families, 16 poses each, no classroom, 1680x1760,
reuse-off and reuse-on each with seeds 330001/330002 (640 samples). Formal
reference: 4096/8192/16384 spp per independent seed, unchanged convergence
thresholds. The new formal profile is `renderer-formal-single-gpu.json`.
Preflight is 168x176, one noisy seed, 64 reference spp.

New RAW root:
`/data2/syq/stereo-oidn-quest3-d1-small-v1/formal-capture-single-gpu-mask-fixed-20260914`.
Final samples remain under data1/syq and geometry/static under data3/syq via the
existing symlinks. No NAS or /ssd. The original dataset entry is restored only
after publication. Existing models still derive from superseded data; no training
is performed here.

## Authorized replacement and recovery limits

After the local GPU smoke passes, these old RAW roots are deleted to free about
113 GB (decimal). Their configs/manifests/logs are backed up, NOT their images:

- `/data2/syq/stereo-oidn-quest3-d1-small-v1/formal-capture-dual-gpu-linux-v1`
- `/data2/syq/stereo-oidn-quest3-d1-small-v1/formal-capture-single-gpu-fixed-20260914`

Old NPZ payloads are retained until the new formal RAW passes, then these exact
directories are replaced (again, metadata backup is not a recoverable data copy):

- `/data1/syq/stereo-oidn-quest3-d1-small-v1/dataset-samples-linux-v1`
- `/data3/syq/stereo-oidn-quest3-d1-small-v1/dataset-linux-v1/geometry`
- `/data3/syq/stereo-oidn-quest3-d1-small-v1/dataset-linux-v1/static`

Actual removals are recorded in `removed-payloads.jsonl`. Both old configurations
and old training outputs are preserved. The old dataset manifest remains named
`dataset_manifest.INVALID-pre-pt-restir-fix.json`; do not train from it.

## Quality gates and known limits

Background albedo NaN is allowed ONLY when depth==1 and both uint32 surface keys
are 0xffffffff. All infinities and all other nonfinite AOV/reference values fail.
Preprocessing uses its existing background-to-zero convention and NPZ arrays
are verified finite. This is not a broad NaN bypass.

Formal reference states exhausting their SPP budget without converging block
NPZ publication. Previous MASK validation did not certify formal convergence.
Its 9 CTest image-comparison failures due to missing `compare` and about 4.2e-5
raw Rig view-matrix residual remain documented; no tolerances were relaxed.
The pipeline pauses on errors or less than 20 GiB free on relevant data disks.
This is a guard, not a disk reservation against other tasks.

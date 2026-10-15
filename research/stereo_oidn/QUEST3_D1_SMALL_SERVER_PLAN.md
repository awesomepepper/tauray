# Quest 3 D1-small server generation plan

This is the final Linux/container plan for the Quest-3-resolution D1-small
Stereo OIDN corpus.  It uses only `/data1/syq`, `/data2/syq`, and
`/data3/syq`.  It does not use the container root filesystem, `/ssd`, or any
NAS mount.

## Sealed corpus contract

| Split | Scene families | States | Noisy samples |
| --- | --- | ---: | ---: |
| train | bathroom, breakfast-room, living-room-2, modern-hall, staircase | 80 | 320 |
| validation | veach-ajar, coffee-maker | 32 | 128 |
| test | bathroom2, living-room, kitchen | 48 | 192 |
| total | 10 | 160 | 640 |

`classroom` is absent from every split and every render profile.  It appears
only in `generation_manifest.json` as an explicit exclusion record.

Every state has exactly four noisy samples:

- seed `330001`, reuse off (`B`);
- seed `330001`, reuse on (`C`);
- seed `330002`, reuse off (`B`); and
- seed `330002`, reuse on (`C`).

Formal references use independent seeds `940001` and `940002`, start at 4096
spp per seed, and may adapt to 8192 or 16384 spp.  Formal eye resolution is
1680x1760, warmup is 16 frames, and one displayed frame is retained.

The low-resolution preflight covers all 160 states at 168x176, with seed
`339999` and both reuse modes.  It therefore has 320 noisy samples, while the
reference audit still has 160 state records.

## GPU execution contract

Vulkan physical-device indices `0` and `2` are the two NVIDIA RTX A6000s on
this container.  Vulkan index `1` is llvmpipe and must not be selected.

Stereo ReSTIR v2.1 itself requires exactly one GPU per Tauray process.  The
runner therefore uses:

- `--devices=0,2` for reference path tracing, where Tauray supports native
  multi-device work distribution; and
- two concurrent v2.1 queues, whose subprocesses use `--devices=0` and
  `--devices=2` respectively.

All seeds and both reuse modes for one state stay on the same GPU.  The formal
plan assigns 80 complete states and 320 noisy jobs to each A6000.  Do not
replace this with one v2.1 process using `--devices=0,2`; that renderer rejects
multi-GPU contexts.

Before any future run, verify that the Vulkan ordering has not changed:

```bash
vulkaninfo 2>/dev/null \
  | rg 'deviceName|VK_KHR_(acceleration_structure|ray_tracing_pipeline)'
nvidia-smi --query-gpu=index,name,uuid,pci.bus_id --format=csv,noheader
```

## Disk layout and measured budget

| Disk | Content | Formal projection / gate |
| --- | --- | ---: |
| `/data2/syq` | source, scenes, environment, config, logs, preflight, formal RAW | pilot projection 121.17 GB; require at least 250 GB free before capture |
| `/data1/syq` | final `samples/*.npz` payload | 302.78 GB; require at least 360 GB free before preprocess |
| `/data3/syq` | dataset root, geometry, static reference targets, manifest | 109.76 GB; require at least 165 GB free before preprocess |

The sample, geometry, and static projections are based on an actual
full-resolution, two-state pilot.  `np.savez` is uncompressed, so their size
scales almost exactly with state/sample count.  RAW contains lossless EXR and
is scene-content dependent; the 250 GB capture gate deliberately exceeds the
121.17 GB pilot projection.

The completed pilot is retained at:

```text
/data2/syq/stereo-oidn-quest3-d1-small-v1/capacity-pilot-dual-gpu-v2-capture-linux-v1
/data1/syq/stereo-oidn-quest3-d1-small-v1/capacity-pilot-dual-gpu-v2-samples-linux-v1
/data3/syq/stereo-oidn-quest3-d1-small-v1/capacity-pilot-dual-gpu-v2-dataset-linux-v1
```

Its archive verification passed for 8 samples and 12 unique NPZ files.

## Session setup

Run long jobs inside one tmux session.  Do not run two capture commands against
the same output root.

```bash
tmux new -s stereo-data

REPO=/data2/syq/code/tauray-stereo-oidn-rig-replay-data
SCENES=/data2/syq/scenes/gltf-research-scenes
RUN=/data2/syq/stereo-oidn-quest3-d1-small-v1
PY=/data2/syq/envs/stereo-oidn/bin/python

FORMAL_RAW="$RUN/formal-capture-dual-gpu-linux-v1"
DATASET_REAL=/data3/syq/stereo-oidn-quest3-d1-small-v1/dataset-linux-v1
SAMPLES_REAL=/data1/syq/stereo-oidn-quest3-d1-small-v1/dataset-samples-linux-v1
DATASET_LINK="$RUN/dataset-linux-v1"

export PYTHONPATH="$REPO/research/stereo_oidn"
cd "$REPO"
mkdir -p "$RUN/logs"
set -o pipefail
```

Basic checks:

```bash
"$PY" --version
"$REPO/build/stereo-v21-metrics" self-test
df -h /data1 /data2 /data3
```

## Reproduce the current profiles

The profiles have already been generated.  Use this command only when they
must be reproduced from the current generator and binaries:

```bash
"$PY" "$REPO/tools/make_quest3_d1_small_dataset.py" \
  --scene-root "$SCENES" \
  --output-root "$RUN" \
  --tauray-exe "$REPO/build/tauray" \
  --metrics-exe "$REPO/build/stereo-v21-metrics" \
  --reference-spp 4096 \
  --reference-chunk-spp 64 \
  --warmup-frames 16
```

Authoritative outputs:

```text
$RUN/config/renderer.json
$RUN/config/renderer-preflight.json
$RUN/config/renderer-capacity-pilot.json
$RUN/config/generation_manifest.json
```

## Capacity gate

Run this before formal capture and again immediately before preprocessing:

```bash
"$PY" - <<'PY'
import shutil

minimum = {
    "/data1": 360_000_000_000,
    "/data2": 250_000_000_000,
    "/data3": 165_000_000_000,
}
for path, required in minimum.items():
    free = shutil.disk_usage(path).free
    print(path, {"free_bytes": free, "required_bytes": required})
    if free < required:
        raise SystemExit(f"capacity gate failed for {path}")
print("capacity gate: pass")
PY
```

If the gate fails, do not start or continue the next large stage.  Free space
or revise the sharding plan first; do not point internal `prepared` or `runs`
directories at arbitrary external paths.

## Full low-resolution preflight

```bash
"$PY" -m stereo_oidn capture \
  --config "$RUN/config/renderer-preflight.json" \
  --repo "$REPO" \
  --output-root "$RUN/preflight-dual-gpu-linux-v1" \
  2>&1 | tee -a "$RUN/logs/preflight-dual-gpu.log"

"$PY" "$REPO/tools/audit_quest3_d1_preflight.py" \
  --profile "$RUN/config/renderer-preflight.json" \
  --experiment-root "$RUN/preflight-dual-gpu-linux-v1/stereo_oidn_quest3_d1_small_v1_preflight" \
  --output-root "$RUN/preflight-audit-dual-gpu-linux-v1"
```

Check the audit mechanically:

```bash
"$PY" - "$RUN/preflight-audit-dual-gpu-linux-v1/preflight_reference_audit.json" <<'PY'
import json
import sys

report = json.load(open(sys.argv[1], encoding="utf-8"))
assert report["state_count"] == 160
assert report["passed_count"] == 160
assert report["failed_count"] == 0
assert report["status"] == "pass"
print("preflight reference audit: pass")
PY
```

Inspect all ten contact sheets under
`$RUN/preflight-audit-dual-gpu-linux-v1/reference_contacts/`.  Confirm usable
views, textures and lighting, and confirm there is no classroom sheet.

Then exercise preprocessing once at low resolution:

```bash
"$PY" -m stereo_oidn preprocess \
  --capture-manifest "$RUN/preflight-dual-gpu-linux-v1/stereo_oidn_quest3_d1_small_v1_preflight/stereo_oidn_capture_manifest.json" \
  --output-root "$RUN/preflight-dataset-dual-gpu-linux-v1" \
  --repo "$REPO" \
  --split-seed 20260830 \
  2>&1 | tee -a "$RUN/logs/preflight-preprocess-dual-gpu.log"
```

Do not begin formal capture until the commands and visual inspection above
pass.

## Create the final cross-disk dataset layout

Run this once, after preflight passes.  The `test` commands deliberately stop
if any target already exists; inspect an existing path instead of overwriting
it.

```bash
test ! -e "$SAMPLES_REAL"
test ! -e "$DATASET_REAL"
test ! -e "$DATASET_LINK"

mkdir -p "$SAMPLES_REAL" "$DATASET_REAL"
ln -sT "$SAMPLES_REAL" "$DATASET_REAL/samples"
```

Preprocessing writes sample NPZ files through that symlink.  The sealed
manifest records their resolved absolute `/data1/syq/...` paths and the normal
hash verifier supports those records.  Geometry, static targets, and
`dataset_manifest.json` remain physically on `/data3/syq`.

## Formal capture

```bash
"$PY" -m stereo_oidn capture \
  --config "$RUN/config/renderer.json" \
  --repo "$REPO" \
  --output-root "$FORMAL_RAW" \
  2>&1 | tee -a "$RUN/logs/formal-capture-dual-gpu.log"
```

Use another tmux pane to monitor both GPUs and all three disks:

```bash
watch -n 2 nvidia-smi
watch -n 60 df -h /data1 /data2 /data3
```

After a recoverable failure, rerun the exact same command with the same config,
binaries, and output root.  Valid completed caches are reused.  Never start a
second writer concurrently.

The formal capture manifest will be:

```text
$FORMAL_RAW/stereo_oidn_quest3_d1_small_v1/stereo_oidn_capture_manifest.json
```

## Formal preprocessing

Run the capacity gate again, then:

```bash
"$PY" -m stereo_oidn preprocess \
  --capture-manifest "$FORMAL_RAW/stereo_oidn_quest3_d1_small_v1/stereo_oidn_capture_manifest.json" \
  --output-root "$DATASET_REAL" \
  --repo "$REPO" \
  --split-seed 20260830 \
  2>&1 | tee -a "$RUN/logs/formal-preprocess-dual-gpu.log"
```

Do not pass `--skip-hash-verification`.

## Final acceptance gate

```bash
"$PY" - "$DATASET_REAL/dataset_manifest.json" <<'PY'
import json
import sys
from collections import Counter, defaultdict
from stereo_oidn.dataset import verify_dataset_archives

path = sys.argv[1]
with open(path, encoding="utf-8") as source:
    manifest = json.load(source)

samples = manifest["samples"]
split_counts = Counter(sample["split"] for sample in samples)
reuse_counts = Counter(sample["reuse"] for sample in samples)
groups = defaultdict(set)
for sample in samples:
    assert sample["scene"] != "classroom"
    groups[(sample["scene"], sample["seed"], sample["frame"])].add(
        sample["reuse"]
    )

assert manifest["dimensions"] == {"width": 1680, "height": 1760}
assert manifest["capture_mode"] == "synchronous_stage"
assert len(samples) == 640
assert dict(split_counts) == {"train": 320, "validation": 128, "test": 192}
assert dict(reuse_counts) == {"off": 320, "on": 320}
assert len(groups) == 320
assert all(modes == {"off", "on"} for modes in groups.values())

verification = verify_dataset_archives(path)
assert verification["status"] == "pass"
assert verification["samples"] == 640
assert verification["unique_archives"] == 960
print("split counts:", dict(split_counts))
print("reuse counts:", dict(reuse_counts))
print("archive verification:", verification)
PY
```

Only after that gate passes, add the convenient unified entry under the
`/data2` experiment directory:

```bash
ln -sT "$DATASET_REAL" "$DATASET_LINK"
readlink -f "$DATASET_LINK/dataset_manifest.json"
```

The training entry point is then:

```text
/data2/syq/stereo-oidn-quest3-d1-small-v1/dataset-linux-v1/dataset_manifest.json
```

Keep the formal RAW directory, configs, manifests, and logs until downstream
training and an independent integrity check have succeeded.  Do not move
archive targets afterward: the sealed manifest intentionally records resolved
paths and hashes.

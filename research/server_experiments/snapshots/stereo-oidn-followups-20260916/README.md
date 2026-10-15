# One-shot server followups, 2026-09-16

These are tmux-hosted server dependency watchers, not cloud reminders. They run
after an SSH/client disconnect, but do not automatically survive container reboot.
Each polls every 300 seconds, reconfirms readiness after 30 seconds, and stops on
failure. A 72-hour prerequisite wait limit prevents an unattended permanent poll.

## Task 1: veach-ajar NPZ

Session `stereo-veach-npz-20260916`:

```bash
tmux new-session -d -s stereo-veach-npz-20260916 'bash /data2/syq/stereo-oidn-followups-20260916/watch-veach.sh'
```

Requires GPU0 reference producer complete, 28/28 branches, 14/14 new states passed,
plus the prior two accepted states, source-unchanged report, released job lock,
and GPU0 idle. Uses the correctly weighted 65536-SPP merged references, not old
16384/32768 data. CPU-only preprocessing writes 16 states / 64 samples to:

`/data1/syq/stereo-oidn-veach-npz-65536-20260916`

Uses the same frozen converter as the existing 128-state job. Lossless compression,
per-array byte-identical roundtrip, finite values and hashes are checked. Keeps
35 GiB disk reserve. Veach remains **validation**, never training.

Status/log: `veach/status.json`, `veach/pipeline.log` here.

## Task 2: full dataset verification and formal PA/C training

Session `stereo-formal-after-npz-20260916`:

```bash
tmux new-session -d -s stereo-formal-after-npz-20260916 'bash /data2/syq/stereo-oidn-followups-20260916/watch-training.sh'
```

Requires both 128-state and 16-state preprocessing complete successfully with
producer locks released, PA/C smoke passed, and all reference quality gates passed.
Combines metadata without copying NPZ, verifies 576 samples / 864 unique archives,
fixed splits, both reuse modes, two noisy seeds and 144 accepted states. Rejects
foreign/old NPZ paths, duplicates, missing samples and stale reference SPP.

Final dataset and configuration/output root:

`/data2/syq/stereo-oidn-quest3-d1-training-mask-fixed-20260916`

- `dataset/dataset_manifest.json`, `dataset/READY.json`: published only after full hash validation.
- Train 4 families / 64 states / 256 samples: bathroom, living-room-2, modern-hall, staircase.
- Validation 2 families / 32 states / 128 samples: coffee-maker, veach-ajar.
- Test 3 families / 48 states / 192 samples: bathroom2, kitchen, living-room.
- Breakfast-room excluded. No train/validation/test reshuffle.
- PA and C (`centered-trunk-h4-h2-compact-splat`) each use physical GPU0+GPU1
  simultaneously with **two-rank DDP**. Run PA first, then C, not one model per GPU.
- From pinned official OIDN weights, no resume or smoke checkpoint reuse.
- 40 epochs, per-rank microbatch 1 x world size 2 x accumulation 1 = global batch 2;
  seed/lr/loss/regularization/worker
  settings inherited unchanged; no added backbone freeze or warm-start experiment.
- New `config/formal-<model>.json`, `formal/<model>/`, `logs/<model>.log`.
- Only train/validation are used during training; test is never optimized/scored for selection.
- No automatic export or evaluation. Previous training outputs remain untouched.

Waits for both GPUs to be idle before launch; exposes both UUIDs to torchrun,
with `--standalone --nnodes=1 --nproc-per-node=2 --max-restarts=0`.
Before either formal model, BOTH architectures must pass a fresh two-rank smoke
test on real train/validation samples: official initialization, forward/backward,
two optimizer updates per rank, finite values, and rank0-only checkpoint writes.
Smoke checkpoints are isolated in `smoke-ddp/` and never resumed for formal runs.
`training/LAUNCHED.json`, watcher locks and separate per-rank locks prevent duplicate
launches/writes. Per-rank guards reject nonfinite loss/gradients/weights and verify
the first update. Parent monitors torchrun, disk reserve, a 30-minute smoke limit,
and a 7-day limit per formal model. On failure it stops without starting the next
phase, deleting checkpoints, falling back to single GPU, or automatically resuming.

Status/log: `training/status.json`, `training/pipeline.log`; per-model execution
records live under `pa/` and `c/`. Exact commands, configs, source fingerprints,
and dependencies are stored in `plan.json`, per-model `command.json` and
`rank-0-start.json` / `rank-1-start.json`.

## Verification and operation

`selftest.json`: trigger guards, reference adapter, real-source metadata grid,
unchanged hyperparameters and path-isolation tests (no GPU).
`merge-selftest.json`: full merger exercised with 864 tiny fixture NPZ files;
fixtures are under `merge-test-fixtures`, never the production dataset paths.
Existing single-GPU forward/backward/optimizer tests in the preparation job's
`smoke/<model>/smoke-result.json` have passed. They are NOT substitutes for the
new required DDP smoke tests, which run only after both GPUs are released.

Do not edit frozen scripts/configs after launch or blindly restart after failure.
Inspect the task status and existing outputs first. Automatic resume is disabled.
To cancel while a watcher is waiting, stop only its named tmux session. Once
training has started, child training processes have independent process groups;
merely killing tmux is not a reliable way to stop training. Request controlled
termination and inspect the recorded child PIDs first.

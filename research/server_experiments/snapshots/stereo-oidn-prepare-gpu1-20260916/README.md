# GPU1 completion-triggered preparation (2026-09-16)

This is a server-side one-shot watcher in tmux, not a cloud scheduled task.
It survives a client/SSH disconnect but not a server/container reboot.

Session: `stereo-prepare-gpu1-20260916`

Launch command:

```bash
tmux new-session -d -s stereo-prepare-gpu1-20260916 'bash /data3/syq/stereo-oidn-prepare-gpu1-20260916/launch.sh'
```

## Trigger

Every 300 seconds, require living reference stage `complete-awaiting-review`,
28/28 branches, 14/14 newly audited states passed, all 16 living states passed,
source-unchanged result, released reference job lock, and physical GPU1 idle
(UUID GPU-17b043b5-1d91-1224-f151-ae4faeffe4fc, utilization <=5%, memory <256 MiB,
no CUDA compute processes). Confirm again 30 seconds later before starting.
Failed quality or failed producer terminates the watcher, not a successful trigger.
Wait deadline: 24 hours. A lock prevents duplicate watcher instances.

## Scope and safety

- Frozen copy of current Python code in `code/`; hashes and source Git status in `plan.json`.
- Preserve original RAW, original dataset aliases/manifests, original configs and repository.
- 128 states / 512 samples (both reuse modes, two noisy seeds).
- Train: bathroom, living-room-2, modern-hall, staircase (64 states).
- Validation: coffee-maker (16 states); veach-ajar is deliberately pending, not moved to train.
- Test: bathroom2, kitchen, living-room (48 states).
- Breakfast-room excluded from this derived preparation subset; its original data are retained.
- Living uses accepted 32768-SPP merged branches, including two earlier pilot states.
- All other selected states require original reference quality pass.
- New artifacts only under this directory on data3. Never use NAS or /ssd.
- NPZ uses lossless compression with per-array byte-identical roundtrip, finite checks,
  source/archive hashes, and family-level split validation. No precision/field reduction.
- Require 35 GiB free reserve plus temporary archive allowance; stop on failure.
- Prepare bathroom-p00 and coffee-maker-p00 first, then real-data PA and C smoke tests.
- Smoke uses reuse-on samples, original official OIDN weights, 1 epoch capped at 2
  train microbatches, batch 1 x accumulation 2, one verified optimizer update per model.
- Smoke initialization, gradients, parameter updates, losses and saved weights are checked.
- Only physical GPU1 is exposed to smoke children; GPU0 reference job is untouched.
- Finish remaining states sequentially and publish a separate PARTIAL dataset manifest.
- No formal training, automatic evaluations, source reference replacement, or old checkpoint resume.
- Timeout/failure stops automatically, retains outputs and records `status.json`; no blind retry.

## Outputs

- `status.json`, `pipeline.log`, `progress.json`: state and progress.
- `selftest.json`, `setup-verification.json`: setup checks (CPU, not the future GPU smoke result).
- `reference-acceptance.json`, `selected-capture.json`: derived reference provenance.
- `dataset/states/<state>/`: independent state manifests, NPZ, verification report.
- `dataset/dataset_manifest.json`: final 128-state subset, only written after all states finish.
- `config/smoke-*.json`, `logs/*.log`, `logs/*.command.json`: exact smoke configs/commands/logs.
- `smoke/<model>/smoke-result.json`: actual GPU smoke verdict (only after running).
- `results.json`: final verdict; veach-ajar remains pending for later integration.

Do not restart `launch.sh` after it has triggered: existing archives are protected
against overwrite and must first be inspected. To cancel while still waiting,
stop only the `stereo-prepare-gpu1-20260916` tmux session, never the reference sessions.

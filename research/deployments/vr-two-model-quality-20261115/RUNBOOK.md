# Two-model VR motion quality test and persistent GPU supervision

User authorization: pause the active GPU1 H16-off training queue, compare frozen
epoch-2000 H16 LS-D/reuse-on and Mono-FT/reuse-off using the agreed image, video,
and geometric diagnostic metrics. Resume the existing training on either free
GPU; migrate to two GPUs when both are free. Monitor after quality testing ends.
The user explicitly prohibited storing this test in `/home`.

Output: `/ssd8/syq/vr-two-model-quality-20261115`.
Source: this directory on `/ssd7`. Python metrics environment:
`/ssd7/syq/stereo-oidn-migration/environment/vr-quality`.
Metric model downloads are on SSD8 under `cache/torch`.

The detached tmux session `vr-quality-gpu-resume-20261116` runs `guardian.py`.
It reads `quality-request.json`, launches the full `run.py` queue, and keeps
checking GPUs every 60 seconds after the worker exits, successfully or otherwise.
It does not finish when the quality worker finishes. The current ownership and
progress are in `supervisor.json`, `gpu-checks.jsonl`, `quality.log`, and
`status.json`. The supervisor and training controller have independent locks.

Idle requires no visible compute PID, at most 128 MiB allocated, and utilization
at most 2%, continuously for 600 seconds. Missing telemetry is not idle. GPU0 has
an unrelated job whose PID may be hidden; its memory/utilization must still block
training. GPU1 is reserved through preparation and the entire quality queue.

Training queue: `/ssd7/syq/stereo-oidn-migration/outputs/scf-h16-off-sequence-20261115`.
The current recovery paused state is epoch 790, full optimizer/scheduler/scaler/RNG
checkpoint verified by SHA256. The first run paused at epoch 439 and subsequently
resumed automatically after the metric process exceeded the assistant's 3-hour
timeout. Prior supervisor state is archived under `recovery-20261116`.
Only the two initial pause markers whose modification times were recorded in
`owned-pause-markers.json` may be cleared. A new/modified user pause is respected.
The unrelated older LS-D queue remains paused.

The wrapper leaves audited controller/training sources unchanged, selects either
available GPU for logical rank 0, and blocks the quality-reserved GPU from dual
migration. Once both devices are available, the existing epoch-boundary
migration and isolated full-state DDP probe/validator are mandatory before formal
dual continuation. Global batch remains eight stereo pairs. A failed or manually
paused trainer is not repeatedly relaunched.

Quality scope: kitchen; static, lateral, and turn-stop fixed camera replays;
1680x1760 per eye; 90 Hz; 30 warmup + 90 measured frames per trajectory, with
frame 29 retained for temporal support. This is a short initial test, not a
seven-scene benchmark. Both conditions share reference images and replay poses.
The compared conditions change both reuse and network, so differences cannot be
attributed only to the network.

The queue automatically performs capture, checkpoint-verified inference, four
early reference/metric samples, remaining reference generation, full metrics,
per-eye FovVideoVDP, stereo videos/crops, and custom residual diagnostics.
References average independent 512-spp seeds (1024 spp total); each frame records
its independent-seed noise estimate. A noise/model MSE ratio above 10% is flagged,
not silently called converged. FovVideoVDP uses explicit synthetic display
assumptions, not a calibrated headset or a binocular comfort measurement.

`summary.json` is only written after all three trajectories finish. Individual
stage markers and arrays allow resuming completed work. Do not launch another
queue while the current worker is alive. `validation/` contains synthetic
identity tests, never experiment results. `alignment-check/result.json` verifies
reference/capture views and unjittered projections; both render paths use the
same fixed jitter sequence. `metric-chain-selftest.json` validates the complete
metrics/video chain on an identical-image fixture.

Recovery on 2026-11-16 removes the overall wall-clock timeout from metric and
preview processes. Per-frame image/diagnostic rows and per-eye JOD scores are
reused on recovery. All numerical motion metrics precede preview exports, so a
slow export cannot delay capture of the next trajectory. Videos are written to
a temporary filename and promoted only after validating the decoded frame count.
The static model videos contain 90 frames and are reused; the old reference
preview contains only 82 frames and will be regenerated. Static numerical metrics
were validated to resume without CUDA and remain exactly unchanged. FovVideoVDP
keeps CPU input frames cached for the current eye, avoiding repeated disk reads
by its temporal window; formulas, display assumptions, and sampling are unchanged.

Monitor stop: create `STOP_SUPERVISOR` in the output directory. This only stops
supervision, not an already running quality or training child. Training pause
uses the original queue's `PAUSE` and epoch-boundary mechanism. Never SIGSTOP a
training process and call its occupied GPU idle.

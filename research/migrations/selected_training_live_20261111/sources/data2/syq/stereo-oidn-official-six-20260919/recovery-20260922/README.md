# Queue continuation, 2026-09-22

All three reuse-off models completed epoch 2000. The previous attempt to start
mono-ft-on failed at CUDA initialization before creating a result directory.
This continuation verifies those completed weights and their training-state
checkpoint checksums, preserves the approved training code/configuration, and
starts mono-ft-on, pa-on, c-on from official weights in order.

GPU0 now has UUID GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6 again;
GPU1 remains GPU-17b043b5-1d91-1224-f151-ae4faeffe4fc. Both are RTX A6000.
The 20260921 launcher binds a GPU0 UUID no longer available; do not restart it.

gpu-check.json records an eager full-frame Mono-FT/reuse-on DDP test with two
planned updates, per-rank microbatch one and accumulation four (global eight
stereo pairs). Formal jobs retain their approved compilation and all settings.
Existing output directories cause a stop, not an overwrite. GPU loss still
stops the queue; no automatic wait/retry or checkpoint resume was introduced.

Persistent session: stereo-six-recovery-20260922

Launch from the experiment root:

```bash
env NUMPY_MADVISE_HUGEPAGE=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /data3/syq/mono-oidn-official-20260918/env/bin/python -B -u \
  recovery-20260922/resume_queue.py > logs/pipeline-recovery-20260922.log 2>&1
```

Formal logs: logs/formal-<model>-on-recovery-20260922.log. Command arrays are
saved beside them as .command.json. queue-status.json points to the current log.
launch.json records this launcher hash, approval hash, GPU bindings and verified
completed checkpoints. Previous failure evidence is preserved in this folder.

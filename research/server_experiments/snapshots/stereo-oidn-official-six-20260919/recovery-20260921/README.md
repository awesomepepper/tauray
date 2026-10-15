# Queue continuation after GPU access restoration, 2026-09-21

The approved model code, training loop, six configs, and approval hashes remain
unchanged. Completed mono-ft-off and pa-off final checkpoints were reloaded and
matched against recorded model hashes and checkpoint checksums recorded inside
the full training-state files.
Those results are not rewritten or retrained.

GPU0 now has UUID GPU-7edb6ed7-7d31-fd39-bc64-ffed654d327f, replacing the original
GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6. GPU1 is unchanged. Both are RTX A6000.
The old run_pipeline.py still contains the previous GPU0 UUID; do not restart
that entry point for this continuation.

resume_queue.py uses the same pipeline.lock and starts only c-off, mono-ft-on,
pa-on, c-on, in that order. All four output directories were absent, so these
are fresh official-weight initializations, not checkpoint resumes. Existing
output directories cause a stop rather than an overwrite.

gpu-check.json records the restored-device NCCL all-reduce and two full-frame
DDP Adam updates using the real C/off training data, global batch eight stereo
pairs, microbatch one pair/rank and four-way accumulation. This recovery check
is eager; the formal task still uses the approved fixed-shape compile mode.

Persistent session: stereo-six-recovery-20260921

Launch (from the experiment root):

```bash
env NUMPY_MADVISE_HUGEPAGE=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /data3/syq/mono-oidn-official-20260918/env/bin/python -B -u \
  recovery-20260921/resume_queue.py >> logs/pipeline-recovery-20260921.log 2>&1
```

Formal logs: logs/formal-<model>-<reuse>-recovery-20260921.log.
Actual command arrays are saved beside each log as .command.json.
queue-status.json includes the current log path and GPU UUIDs.
launch.json records completed-checkpoint verification, launcher hash and approval hash.

The first launcher attempt hit a same-name train-module import collision before
starting any task; it was fixed only in this new launcher. Its traceback is
preserved at the beginning of pipeline-recovery-20260921.log.

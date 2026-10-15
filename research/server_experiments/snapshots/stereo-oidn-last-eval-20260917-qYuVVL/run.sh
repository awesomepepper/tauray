#!/usr/bin/env bash
set -euo pipefail
cd /data2/syq/stereo-oidn-last-eval-20260917-qYuVVL
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=/data2/syq/envs/stereo-oidn-train/bin/python
"$PY" -B -u evaluate.py init
CUDA_VISIBLE_DEVICES=GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6 "$PY" -B -u evaluate.py probe > probe.log 2>&1
CUDA_VISIBLE_DEVICES=GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6 "$PY" -B -u evaluate.py quality > quality.log 2>&1 &
quality_pid=$!
"$PY" -B -u evaluate.py performance-queue > performance-queue.log 2>&1 &
performance_pid=$!
quality_status=0
performance_status=0
wait "$quality_pid" || quality_status=$?
wait "$performance_pid" || performance_status=$?
if (( quality_status != 0 || performance_status != 0 )); then
  echo "evaluation failed: quality=$quality_status performance=$performance_status"
  exit 1
fi
"$PY" -B -u report.py

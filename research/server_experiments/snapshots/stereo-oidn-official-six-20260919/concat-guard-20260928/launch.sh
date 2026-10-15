#!/usr/bin/env bash
# Recorded launch environment. run.py refuses to overwrite samples.jsonl.
set -euo pipefail
export CUDA_VISIBLE_DEVICES=GPU-17b043b5-1d91-1224-f151-ae4faeffe4fc
export PYTHONDONTWRITEBYTECODE=1 NUMPY_MADVISE_HUGEPAGE=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
/data3/syq/mono-oidn-official-20260918/env/bin/python \
  /data2/syq/stereo-oidn-official-six-20260919/concat-guard-20260928/run.py

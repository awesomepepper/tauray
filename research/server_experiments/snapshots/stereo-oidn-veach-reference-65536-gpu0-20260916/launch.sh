#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/data2/syq/stereo-oidn-veach-reference-65536-gpu0-20260916/tmp
export XDG_CACHE_HOME=/data2/syq/stereo-oidn-veach-reference-65536-gpu0-20260916/cache
cd /data2/syq/stereo-oidn-veach-reference-65536-gpu0-20260916
exec /data2/syq/envs/stereo-oidn/bin/python -B -u collect.py run >> pipeline.log 2>&1

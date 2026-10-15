#!/usr/bin/env bash
set -euo pipefail
cd /data2/syq/stereo-oidn-followups-20260916
export CUDA_VISIBLE_DEVICES=''
exec /data2/syq/envs/stereo-oidn/bin/python -B -u followups.py watch-training >> training/pipeline.log 2>&1

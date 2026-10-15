#!/usr/bin/env bash
set -euo pipefail
cd /data3/syq/stereo-oidn-prepare-gpu1-20260916
exec /data2/syq/envs/stereo-oidn/bin/python -B -u prepare.py watch >> pipeline.log 2>&1

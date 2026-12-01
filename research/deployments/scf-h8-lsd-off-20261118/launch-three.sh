#!/usr/bin/env bash
set -euo pipefail
source /ssd7/syq/stereo-oidn-migration/repo/tools/rtx4090_env.sh
cd /ssd8/syq/scf-h8-lsd-off-20261118
exec python -u controller_three.py >> /ssd3/syq/scf-h8-lsd-off-20261118/three-controller.log 2>&1

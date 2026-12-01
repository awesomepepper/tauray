#!/usr/bin/env bash
set -euo pipefail
source /ssd7/syq/stereo-oidn-migration/repo/tools/rtx4090_env.sh
cd /ssd7/syq/stereo-oidn-migration/outputs/scf-h16-off-sequence-20261115
exec python -u controller.py >> controller.log 2>&1

#!/usr/bin/env bash
set -euo pipefail
source /ssd7/syq/stereo-oidn-migration/repo/tools/rtx4090_env.sh
cd /ssd7/syq/stereo-oidn-migration/outputs/scf-lsd-sequence-20261112
exec python -u sequence.py >> controller.log 2>&1

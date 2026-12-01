#!/usr/bin/env bash
set -euo pipefail
source /ssd7/syq/stereo-oidn-migration/outputs/h8-kernel5-on-20261111/env.sh
cd "$H8_KERNEL_RUN"
# Shared exclusive GPU lease for this experiment; do not stop any foreign process.
exec 9>"$H8_KERNEL_RUN/gpu1.lock"
flock -n 9
python - <<'PY'
import subprocess,json,os
from pathlib import Path
r=Path(os.environ['H8_KERNEL_RUN'])
a=json.loads((r/'audits/approved.json').read_text());assert a['complete'] and a['world_size']==1
rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
assert os.environ['CUDA_VISIBLE_DEVICES'] not in rows, rows
PY
python -u train.py >> logs/train.log 2>&1
# Only a completed epoch2000 run may enter final evaluation; pauses do not.
if python - <<'PY'
import json,sys
s=json.load(open('results/status.json'));sys.exit(0 if s['epoch']==2000 and s['stage']=='complete' else 1)
PY
then
    python -u evaluate.py >> logs/evaluate.log 2>&1
fi

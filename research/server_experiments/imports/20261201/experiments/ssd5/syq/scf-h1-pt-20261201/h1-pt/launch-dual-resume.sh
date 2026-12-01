#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source ./env.sh
exec >>logs/controller-dual-resume.log 2>&1
exec 9>controller.lock
flock -n 9
exec 8>/ssd7/syq/stereo-oidn-migration/outputs/scf-lsd-gpu0-gpu1.lock
flock -n 8
IFS=, read -r first second <<< "$CUDA_VISIBLE_DEVICES"
exec 7>"/ssd8/syq/gpu-training-leases/$first.lock"
exec 6>"/ssd8/syq/gpu-training-leases/$second.lock"
flock -n 7
flock -n 6
python - <<'PY'
import os,subprocess
selected=set(os.environ['CUDA_VISIBLE_DEVICES'].split(','))
used=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
assert not selected.intersection(used.splitlines()),used
PY
ddp=(python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 train_dual_resume.py --allow-world-size-change)
if [[ ! -f audits/approved.json ]]; then
 if [[ ! -f dual-smoke/latest.training.pth ]]; then
  "${ddp[@]}" --result-dir dual-smoke --smoke --end 4 --stop-after 1 >>logs/smoke.log 2>&1
 fi
 if ! python -c 'import json; raise SystemExit(json.load(open("dual-smoke/status.json"))["epoch"]!=4)'; then
  "${ddp[@]}" --result-dir dual-smoke --smoke --end 4 >>logs/smoke.log 2>&1
 fi
 python validate_smoke.py
fi
"${ddp[@]}" >>logs/formal-dual-resume.log 2>&1

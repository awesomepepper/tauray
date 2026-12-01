#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source ./env-three.sh
exec >>logs/controller-three.log 2>&1
exec 9>controller.lock
flock -n 9
exec 8>/ssd7/syq/stereo-oidn-migration/outputs/scf-lsd-gpu0-gpu1.lock
flock -n 8
IFS=, read -r first second third <<< "$CUDA_VISIBLE_DEVICES"
exec 7>"/ssd8/syq/gpu-training-leases/$first.lock"
exec 6>"/ssd8/syq/gpu-training-leases/$second.lock"
exec 5>"/ssd8/syq/gpu-training-leases/$third.lock"
flock -n 5
flock -n 7
flock -n 6
python - <<'PY'
import os,subprocess
selected=set(os.environ['CUDA_VISIBLE_DEVICES'].split(','))
used=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
assert not selected.intersection(used.splitlines()),used
PY
ddp=(python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=3 train_three.py --allow-world-size-change)
if [[ ! -f audits/triple-validation.json ]]; then
 mkdir -p triple-smoke
 cp dual-smoke/attempts/*/checkpoints/epoch-0001.training.pth triple-smoke/latest.training.pth
 "${ddp[@]}" --smoke --result-dir triple-smoke --end 2 >>logs/triple-smoke.log 2>&1
 python validate_three.py
fi
"${ddp[@]}" >>logs/formal-three.log 2>&1

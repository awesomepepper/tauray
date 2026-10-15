#!/usr/bin/env bash
set -u -o pipefail

RUN_ROOT=/data2/syq/stereo-oidn-quest3-d1-training-v1/formal/centered-trunk-h4-h2-pa-splat
CONFIG=/data2/syq/stereo-oidn-quest3-d1-training-v1/config/formal-centered-trunk-h4-h2-pa-splat.json
REPO=/data2/syq/code/tauray-stereo-oidn-rig-replay-data
PYTHON=/data2/syq/envs/stereo-oidn-train/bin/python
INTEGRATION=/data2/syq/stereo-oidn-quest3-d1-training-v1/config/centered-trunk-h4-h2-pa-splat-integration.json

umask 002
mkdir -p "$RUN_ROOT"
if find "$RUN_ROOT" -maxdepth 1 -type f \( -name '*.safetensors' -o -name 'train_manifest.json' \) -print -quit | grep -q .; then
  echo "refusing to overwrite existing formal PA training products" >&2
  exit 73
fi
cp --no-clobber "$CONFIG" "$RUN_ROOT/formal-config.snapshot.json"
cp --no-clobber "$INTEGRATION" "$RUN_ROOT/integration.snapshot.json"
printf '%s\n' 'env -u WORLD_SIZE -u RANK -u LOCAL_RANK -u LOCAL_WORLD_SIZE CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/data2/syq/code/tauray-stereo-oidn-rig-replay-data/research/stereo_oidn PYTHONUNBUFFERED=1 /data2/syq/envs/stereo-oidn-train/bin/python -m stereo_oidn train --config /data2/syq/stereo-oidn-quest3-d1-training-v1/config/formal-centered-trunk-h4-h2-pa-splat.json --device cuda --initial-weights /data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza --repo /data2/syq/code/tauray-stereo-oidn-rig-replay-data' > "$RUN_ROOT/launch-command.txt"

nvidia-smi --query-gpu=timestamp,index,uuid,memory.used,utilization.gpu,temperature.gpu --format=csv,nounits -l 5 > "$RUN_ROOT/gpu-monitor.csv" 2> "$RUN_ROOT/gpu-monitor.stderr" &
MONITOR_PID=$!
cleanup_monitor() {
  if kill -0 "$MONITOR_PID" 2>/dev/null; then
    kill "$MONITOR_PID" 2>/dev/null || true
    wait "$MONITOR_PID" 2>/dev/null || true
  fi
}
trap cleanup_monitor EXIT INT TERM

env -u WORLD_SIZE -u RANK -u LOCAL_RANK -u LOCAL_WORLD_SIZE \
  PATH=/data2/syq/envs/stereo-oidn-train/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  CUDA_VISIBLE_DEVICES=0 \
  PYTHONPATH=/data2/syq/code/tauray-stereo-oidn-rig-replay-data/research/stereo_oidn \
  PYTHONUNBUFFERED=1 \
  "$PYTHON" -m stereo_oidn train \
    --config "$CONFIG" \
    --device cuda \
    --initial-weights /data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza \
    --repo "$REPO" 2>&1 | tee "$RUN_ROOT/console.log"
STATUS=${PIPESTATUS[0]}
printf '%s\n' "$STATUS" > "$RUN_ROOT/exit.status"
exit "$STATUS"

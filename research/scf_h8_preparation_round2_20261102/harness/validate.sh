#!/usr/bin/env bash
set -euo pipefail
cd /data2/syq/code/tauray-stereo-oidn-rig-replay-data
env SCF_GEOMETRY_TEST_GPU=1 \
 SCF_FRONTEND_LIBRARY=/data2/syq/stereo-oidn-h8-prep-round2-20261102/build/libfrontend.so \
 SCF_WRITEBACK_LIBRARY=/data2/syq/stereo-oidn-h8-prep-opt-20261102/build/libwriteback.so \
 SCF_ROUTING_LIBRARY=/data2/syq/stereo-oidn-routing-opt-20261101/librepo-routing.so \
 CUDA_VISIBLE_DEVICES=GPU-9b007ef7-fb93-d395-3913-b87617b626b3 \
 PYTHONDONTWRITEBYTECODE=1 \
 TMPDIR=/data2/syq/stereo-oidn-h8-prep-opt-20261102/tmp \
 TORCHINDUCTOR_CACHE_DIR=/data2/syq/stereo-oidn-h8-prep-opt-20261102/cache \
 PYTHONPATH=research/stereo_oidn:/data2/syq/stereo-oidn-scf-h4-20261020/testdeps \
 /data3/syq/mono-oidn-official-20260918/env/bin/python -m pytest -q -s -p no:cacheprovider \
 research/stereo_oidn/tests/test_inference_routing.py \
 research/stereo_oidn/tests/test_inference_camera.py \
 research/stereo_oidn/tests/test_inference_schedule.py \
 research/stereo_oidn/tests/test_inference_frontend.py \
 research/stereo_oidn/tests/test_inference_preparation.py \
 2>&1 | tee /data2/syq/stereo-oidn-h8-prep-round2-20261102/gpu-unit-tests.txt

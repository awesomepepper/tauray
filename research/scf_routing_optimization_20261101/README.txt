Routing optimization evidence, 2026-11-01

RESULTS.txt: stage/scene/quality summary. stages.csv: all paired timing rows.
summary.json: aggregate metrics, source/build hashes and StereoFG provenance.
Source scripts in this folder are archival copies of the server experiment,
not standalone portable benchmarks: they import earlier frozen benchmark
adapters, archives and checkpoints. Original executable workspace:
  /data2/syq/stereo-oidn-routing-opt-20261101
Run there, not in this archival directory. The scripts require verified GPU
pause evidence and explicit compiled library. Do not run concurrent GPU tests.

Deployment source and documentation:
  research/stereo_oidn/stereo_oidn/inference_routing.py
  research/stereo_oidn/stereo_oidn/native_inference/routing.cu
  research/stereo_oidn/docs/scf_routing_inference.txt
  tools/build_scf_routing.py

Validation commands (original experiment, same Python for all):
  /data3/syq/mono-oidn-official-20260918/env/bin/python
  CUDA_VISIBLE_DEVICES=GPU-9b007ef7-fb93-d395-3913-b87617b626b3
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
  python screen.py --gather-mode 0  (rejected slower alternative)
  python run_suite.py              (14 samples, 4 variants, selected mode 1)
  python screen.py --packaged-wrapper
  python summarize.py

Packaged unit tests: 11 passed, 0 skipped.
Use PYTHONPATH=<repo>/research/stereo_oidn:/data2/syq/stereo-oidn-scf-h4-20261020/testdeps
and SCF_ROUTING_LIBRARY=/data2/syq/stereo-oidn-routing-opt-20261101/librepo-routing.so
  python -m pytest -q -p no:cacheprovider research/stereo_oidn/tests/test_inference_routing.py
The training Python has no pytest installed; reused existing external testdeps
without modifying the shared training environment. The standalone unit.py also
passed 10 synthetic CUDA cases using the packaged library.

Production/default renderer inference is NOT implicitly switched to this backend.
No new end-to-end renderer frame timing was measured. The 14.2% result is only
the measured whole network forward improvement over the preceding optimized
frontend/native-v2 baseline, not a claim about full-frame rendering speed.

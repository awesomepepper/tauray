Final selected inference backend: ../stereo_oidn/stereo_oidn/inference_native_cuda.py
CUDA source: ../stereo_oidn/stereo_oidn/native_inference/kernels.cu
Build tool: ../../tools/build_scf_native.py
Usage and limits: ../stereo_oidn/docs/scf_native_inference.txt
CUDA tests: ../stereo_oidn/tests/test_inference_native_cuda.py

Server experiment and full provenance:
  /data2/syq/stereo-oidn-scf-native-equivalence-20261028
  native-v2.so.json (build/source/binary hashes), audit.json, results.json
  56 real-renderer runs including 14 final-candidate runs; 18 CUDA unit tests.

RESULTS.txt and the CSV files snapshot the final selected measurements.
The first native.so prototype is NOT the selected binary. Use native-v2.so or
build from the repository CUDA source; it preserves nonfinite output behavior.
No training checkpoints, renderer datasets, binaries, or third-party dependency
trees are duplicated in this directory.

SCF H4-return WideCanvas frontend optimization

Implementation:
  research/stereo_oidn/stereo_oidn/inference_frontend.py
  research/stereo_oidn/stereo_oidn/native_inference/frontend.cu
  tools/build_scf_frontend.py
  research/stereo_oidn/tests/test_inference_frontend.py
Usage/constraints:
  research/stereo_oidn/docs/scf_frontend_inference.txt

Server experiment: /data2/syq/stereo-oidn-front-opt-20261029
  audit.json, before/worktree.tar.gz, before/tracked.patch:
    preexisting uncommitted changes preserved before work.
  before/paused.training.pth: complete LocalSkip/direct epoch435 training state.
  quality-<scene>-<pose>.json: same-data quality checks for both eyes.
  live/<scene>-<pose>-{before,after,rt}/:
    launch commands, renderer/worker logs, unprofiled frame timing,
    detailed CUDA-event phases and CUPTI kernel traces.
  results.json, RESULTS.txt, common.csv, fullframe.csv: final results.
  provenance.json, repo-libfront.so.json, repo-check.json:
    source/build hashes and packaged-source validation.
  training-resume-verified.json: exact-state two-GPU training restoration.

Seven scenes: kitchen, bathroom, living-room-2, modern-hall, staircase,
bathroom2, living-room. Poses p00 and p08; both eyes; reuse-on only.
Same RTX A6000 GPU0, 1680x1760 per eye, 512-pixel padding on each side of
the central canvas (2704 pixels wide). Training is paused throughout timing.
Each method/scene/pose: 16 warmup frames, 30 unprofiled live frames,
16 instrumented phase frames, 4 CUPTI trace frames. Order reverses at p08.
Before = previous validated native-v2 decoder/PU backend, not older PyTorch
baseline. After = same decoder, new exposure/pack/encoder frontend.
RT = native RT Balanced, including its internal input/output/exposure stages.
Corresponding common functions are not necessarily identical computations.
No fastMath. FP16 features, FP32 convolution accumulation, same checkpoint.

Checkpoint SHA256:
4795d0dc355c2f1e2d3799f82847aa009c024f576aa8232f56ab6f8eb2cc2519
No change to dataset, losses, trained weights, geometry, importance, splat,
fusion, gather, or WideCanvas size. Input channel padding is a detached
inference-only zero extension, not a newly trained architecture.

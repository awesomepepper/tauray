# Official-numerics paired OIDN: six independent finetunes

User-authorized 2026-09-19. No previous code, datasets or checkpoints overwritten.
Status is in queue-status.json and results/<model>-<reuse>/status.json.

## Data and initialization

The original corrected Stereo ReSTIR dataset is reused, NOT the separate mono PT
dataset. Train: bathroom, living-room-2, modern-hall, staircase, bathroom2,
living-room. Each reuse mode has 96 states / 192 stereo pairs (384 eye images).
Kitchen is test-only (32 pairs per reuse mode), no validation, no test-based
checkpoint selection, hyperparameter adjustment, smoke or acceptance tests.
Newnoise/newpose test captures are not added to training. All three architectures
start independently from authenticated official rt_hdr_calb_cnrm.tza, no freeze
or old checkpoint resume. PA/C-specific tensors keep their documented structure
initialization; their initial graph is not claimed to equal Mono.

## Official numerical source

OIDN v2.5.1 commit 6602ee2ca38a1a2a02135beed8f6e68eed630180.
upstream/training is an unmodified copy. Mono uses official UNet(9,3). All runs
import official loss.py, ssim.py and color.py, with RT [0.2]*5 MS-SSIM weights,
11x11/sigma1.5/valid filtering, 0.16 L1 + 0.84 MS-SSIM loss. No stereo auxiliary
losses, extra dropout, mask erosion, AdamW, weight decay or gradient clipping.
Official PU, albedo clipping and normal [-1,1] to [0,1] mapping; no extra normal
renormalization. FP16 photometric caches. Inputs and targets retain official
FP16 training dtype under AMP; MS-SSIM casts to FP32 as upstream does.

## Explicit double-eye adaptations

- Shared exposure sqrt(e_left*e_right), each e computed by untouched official
  autoexposure on full reference during preparation; inference MUST use noisy
  inputs only, inverse PU and divide by shared exposure. Never reuse old unity
  exposure inference. Mono has no feature exchange but shares pair exposure.
- Full 1680x1760 frames, user approved 2026-09-19. No random crop and no linked
  crop-then-zero-pad augmentation. Retain synchronous color/normal permutations,
  flips, transpose and 1% black augmentation with upstream probabilities.
  Geometry uses exact sign/axis transforms, with every original mask entry retained.
  This is official numerical training with declared full-frame adaptations, not
  an identical upstream random-tile sampling distribution or pixel budget.
- FP32 geometric gathers/splats/z decisions/weighted accumulation inside AMP.
  Original PA/C source is copied before this minimal transfer decorator change.
- Per-(epoch,sample) explicit augmentation RNG shared across model types, to make
  comparisons reproducible without depending on parameter-initialization RNG.
- Cache container is mmap NPY (lossless same official FP16 photometric tensors),
  with separate FP32 geometry. No conversion to quantized geometry or RAW deletion.
- Existing point-sampled primary-hit auxiliary maps must be byte-identical across
  seeds/reuse for a state. This is not a claim of multisample antialiased cleanAux.
- Local data/official-weight finetune, not a reproduction of the private corpus
  used to produce original official pretrained weights.

## Training and storage

Python: /data3/syq/mono-oidn-official-20260918/env/bin/python (2.8.0+cu126).
Both GPUs via torchrun DDP; six runs sequential, never duplicate GPU workers.
2000 epochs, global 8 stereo pairs =16 full eye images. Each rank processes one
pair per microbatch with four-way gradient accumulation; 24 updates per epoch,
48000 planned steps per model. Loss divided by four; DDP no_sync for first three
microbatches. This accommodates independent rectangular transposes and leaves
GPU memory headroom. AMP overflow skips are counted separately.
Official Adam defaults and epoch-stepped cosine OneCycleLR, max_lr5e-5,
pct_start0.15, div_factor25, final_div_factor1e4. Mixed precision and requested
compile default (Inductor without CUDA Graph). The attempted reduce-overhead
mode failed its DDP/accumulation smoke with overwritten CUDAGraph intermediates;
failure artifacts are retained in backups/cudagraph-failure-20260919. Numerical
settings are unchanged. Compilation errors are not suppressed and precision is
not reduced as a fallback. TorchDynamo's logged per-function recompile-limit
fallback may leave stereo geometry helpers eager (observed: _pyramid_field);
this is recorded behavior, not a claim that every stereo operation is compiled.
Both full-frame orientations are compiled as fixed shapes (dynamic=False),
avoiding PyTorch 2.8 symbolic-view compilation errors on rectangular transpose.
The failed dynamic-shape smoke is preserved in backups/dynamic-shape-failure-20260919.
Official model checkpoints each epoch; full optimizer/scheduler/scaler and per-rank
RNG state first/every10/final epoch. Rank0 is the only checkpoint writer. Final
epoch2000 selected a priori. No automatic resume or overwrite.

Cache: /data1/syq/stereo-oidn-official-six-20260919.
All other new output: /data2/syq/stereo-oidn-official-six-20260919.
Reserve45GiB on both disks. NUMPY_MADVISE_HUGEPAGE=0 is a process-only performance
setting to avoid observed >minutes NPZ copy stalls (same file loads in0.74s with
the setting); no system hugepage policy or numerical behavior changed.

## Gates

Source hashes, official objective values/gradients, exact Mono official graph,
identity/translation/flip/transpose/padding geometry, all input archive hashes,
finite values, invariant AOVs, exact official FP16 preprocessing and retained
augmentation operation parity per eye, lossless full-frame geometry, finite optimizer updates,
FP32/AMP comparison, six real DDP smoke runs and checkpoint/replica parity.
Only audits/approved.json enables formal training. Any failed gate stops queue.

No trained results or formal launch are implied by this document.

# Pure PT / point-film stereo experiment, 2026-09-24

Approved comparison: PA-PT and Mono-FT-PT, initialized independently from official
OIDN 2.5.1 RT HDR clean-albedo/clean-normal TZA. No ReSTIR checkpoint is resumed.

- Training: bathroom, living-room-2, modern-hall, staircase, bathroom2, living-room.
- Test only: kitchen. No validation and no kitchen-based model selection.
- Existing sixteen poses, 1680 x 1760 per eye, original replay frame16 and63mm rig.
- Ordinary PT, uniform-random, point film, depth8, no reuse/TAA/denoiser.
- 1/2/4/8/16 SPP, two disjoint seed slots:960 training pairs and160 test pairs.
- Reuse authenticated accepted PT targets and point-sampled AOV/geometry.
  Old ReSTIR noisy channels are never loaded into the model.
  The retained auxiliary contract is the raster G-buffer, with its original
  texture filtering and world-space normals (not newly generated RT feature
  albedo/view-normal). Original G-buffer AOVs and actual camera matrices/jitter
  were re-captured and compared exactly on two pilot states. A fixed one-sample
  camera jitter is retained from the source profile; temporal TAA is not run.
- RAW and new official-PU FP16 NPY color caches are on/data1/syq; experiment,
  logs and checkpoints on/data2/syq. Existing static caches remain read-only.
  This uses the proven official numerical cache rather than recompressing NPZ.
- Shared pair reference autoexposure for training; official PU, auxiliary mapping,
  untouched upstream RT L1/MS-SSIM and Adam/OneCycle settings. Full-frame paired
  flips/transpose/channel permutation/1%black augmentation, FP32 geometry.
- Each model uses one A6000, microbatch1 pair, accumulation8, effective batch8.
  400 data epochs x120 planned updates =48,000. Preserve old2000-point OneCycle
  schedule by stepping every24 planned updates. Track actual AMP updates/skips.
- All parameters trainable. Independent output directories, every epoch has
  both weights and full optimizer/scheduler/scaler/RNG recovery state.

Pipeline stops on any failed gate: same-seed exact reproducibility, changed-seed
response, SPP-dispatch comparison using the frozen renderer's own regression
tolerance(rtol.002/atol2e-5), point AOV agreement, authenticated reference targets,
estimated target variance <=1% of16SPP noisy error per eye, numerical/augmentation
parity and full-frame forward/backward/optimizer smoke on both models.

Film point is retained to match existing targets/AOV/geometry, not claimed to be
OIDN's general antialiasing recipe. Distinct RNG stream identities are not a proof
of statistical independence. Reference branch agreement estimates variance, not
integrator bias. No automatic test quality comparisons or selection are run here.

Entrypoint:pipeline.py under tmux. The persistent session survives SSH logout but
cannot bypass revoked GPU permissions. On interruption, inspect status and use
train_pt.py KIND --resume /exact/epoch-NNNN.training.pth; it checks architecture,
configuration, source snapshot and official initialization identity before restoring.

Mono-FT-PT independent comparison baseline

Registry ID: mono-ft-pt; display name: Mono-FT-PT; architecture: official mono UNet.
Checkpoint: /ssd3/syq/mono-ft-pt-epoch0400/weights/epoch-0400.pth
Epoch400, PT inputs, official Balanced TZA initialization, all32 tensors trainable.
The full training state is authenticated for tensor parity only. It is never used
as an automatic resume command. Original package metadata/checkpoints remain unchanged.

This deployment adds an independent registry.json, load_baseline() factory and
evaluation entry. Existing mono-ft-on/off and H16 LS-D PT sources, configuration,
weights, schedules and outputs are not changed. Weights remain outside Git.
All new reports/results/temp/cache files go to /ssd9/syq/mono-ft-pt-20261127.

From this directory:
  source env.sh
  python validate.py
  python evaluate.py --preflight
  python evaluate.py --run --raw-root /path/to/transferred/raw --device cuda:0

For a comparison driver importing this directory:
  from mono_ft_pt import load_baseline, prepare_input, infer
  net = load_baseline('mono-ft-pt', device='cuda:0', dtype=torch.float16)
  x, exposure, eye_exposures = prepare_input(noisy_linear, albedo, world_normal,
                                           device='cuda:0', dtype=torch.float16)
  prediction_linear_hdr = infer(net, x, exposure)
The model also accepts (paired_9channel_input, geometry), matching the original
PairNetwork interface; geometry is unused. Each eye is processed independently
after noisy pair-shared exposure has been determined.

Evaluation reads authenticated float32 linear PT RAW and original albedo/normal
AOVs from the shared migrated sample archives. It estimates official autoexposure
from each noisy eye and shares their geometric mean. It applies official PU in
FP32 without the training-only max clamp, then casts input/weights to FP16.
Prediction uses inverse PU in FP32 divided by the same noisy exposure. Reference
pixels are read only after input construction, solely for metrics.

The CLI has no training-cache fallback: reference-exposed FP16 PU caches cannot
replace noisy RAW. Current preflight lists320 missing eye RAW files and160 raw
complete.json records for the160 kitchen pairs in audits/evaluation-readiness.json.
Expected structure: RAW_ROOT/<state>/<sample-id>/eye_0_0.raw, eye_1_0.raw,
complete.json. Original complete.json must bind sample/SPP/seed and file hashes.
Original sample/reference NPZ archives are reused; no geometry is needed by Mono.
No evaluation, rendering, retraining or background job starts when registering.

CPU verification authenticates package hashes, strictly loads model_state, compares
all tensors with the full training state, checks official initialization, verifies
independent eyes and noisy-only preprocessing, and rejects missing/corrupt RAW.
CPU synthetic checks are not real-data quality results or GPU performance validation.
GPU evaluation is eager full-frame FP16, not a native RT API or optimized sm89 claim.
Validation report: /ssd9/syq/mono-ft-pt-20261127/audits/integration.json

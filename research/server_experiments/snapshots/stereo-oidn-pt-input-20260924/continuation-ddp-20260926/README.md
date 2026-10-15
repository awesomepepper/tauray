# Mono-FT PT two-GPU continuation and automatic kitchen test

Resume the authenticated complete single-GPU epoch30 state. Preserve original
training implementation and prior outputs. New adapter in ddp_train.py uses two
ranks with microbatch1 and accumulation4, preserving global batch8, the exact
global sample groups and per-sample augmentations, Adam moments, AMP scaler and
the 2000-point learning-rate schedule (step every24 global planned updates).
No architecture/freeze/data changes. Floating-point reduction order changes with
DDP, so bitwise equivalence to continued single-GPU optimization is not claimed.
Original CPU/CUDA RNG states are copied into both ranks at the transition;
subsequent full checkpoints retain each rank's RNG separately.

Smoke: resume epoch30 into an independent output;12 optimizer updates, check both
replicas' weight hashes/update counts, finite loss/parameters/moments, exact
optimizer/scheduler/scaler restoration and single checkpoint writer. Smoke
weights are never used to initialize the formal continuation.

Formal: epoch31 through400; one weight checkpoint and one complete restart state
per epoch, only rank0 writes. Touch PAUSE_AFTER_EPOCH or send SIGUSR1 to a trainer
rank to request a checkpoint-boundary exit that also releases both GPUs.
The controller must not auto-test incomplete training.

After formal completion, prepare160 kitchen stereo inputs across two GPUs.
Training/reference-based exposure cache is NOT used for evaluation. Re-read
authenticated PT noisy RAW; estimate per-eye official autoexposure from noisy
only, combine by geometric mean, official PU and original auxiliary transforms,
FP16 inference cache. References are accessed only for error metrics.

Test both final epoch400 models plus noisy and independent-eye official UNet/TZA.
This official-weight baseline shares the noisy-only pair exposure; it is not a
native OIDN RT API speed benchmark. Retain original raster albedo and world-space
normal contract to isolate the input/model comparison; do not silently substitute
ray-traced or view-space auxiliary maps.

Full-frame original-linear HDR RMSE and upstream Hable+sRGB PSNR/SSIM, no mask or
crop, arithmetic mean of per-eye metrics. Report five separate SPP buckets
(1/2/4/8/16), each16poses x2seeds x2eyes, plus an equal-weight overall aggregate.
Save synchronized eager forward+inversePU timings separately, not native-runtime
performance claims. No training-scene full evaluation or new-data generation.

Run controller.py under tmux. Train/preprocess/test use both available A6000 GPUs.
All tests are deferred until training completes; evaluator implementation smoke
uses only two training inputs and does not select or tune checkpoints.
GPU access revocation is not bypassed. Unexpected failures stop the chain and
preserve logs/checkpoints for inspection; no destructive restart/overwrite.

# Three-model single-GPU parallel execution, 2026-09-22

User requested three GPUs to train the three remaining models simultaneously.
No approved original model/data/loss source, base config, or completed reuse-off
result was modified. single_train.py is a separate execution adapter.

| Current physical index | GPU UUID | Model |
| --- | --- | --- |
| 0 | GPU-7edb6ed7-7d31-fd39-bc64-ffed654d327f | pa-on |
| 1 | GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6 | mono-ft-on |
| 2 | GPU-17b043b5-1d91-1224-f151-ae4faeffe4fc | c-on |

Each worker sees its own physical GPU as logical cuda:0. Binding is by UUID,
not by a potentially changing index. One model per GPU; there is no cross-model
DDP or sharing of optimizer/model parameters.

## Preserved training semantics

Each model still uses 1680x1760 full frames, 2000 epochs, global batch eight
stereo pairs (16 eyes), 24 planned updates per epoch, official Adam/OneCycle,
official objective/PU, unchanged architecture/initialization and augmentations.
Per-GPU microbatch remains one pair; accumulation changes from four on each of
two DDP ranks to eight on one GPU. Loss is divided by eight.

DistributedSampler with one replica preserves the shuffled global permutation.
batch-parity.json verifies identical groups of eight samples to the previous
two-rank batches and official-loss/gradient equivalence in FP32. Floating-point
reduction order changes, so identical bitwise training trajectories are NOT claimed.

## Mono continuation

stop_at_checkpoint.py stopped the identified old torchrun at the completed
epoch-10 boundary. All first-ten-epoch artifacts remain in place. Any unsaved
work beginning epoch 11 is discarded. Mono resumes epoch 11 from epoch-0010.pth
plus epoch-0010.training.pth, preserving Adam moments/update counters, scheduler,
AMP scaler and former rank0 CPU/CUDA RNG. Per-sample augmentation is independently
seeded by epoch/index. The new adapter checks exact restored states and LR before
doing any update; see single-gpu-resume.json in its smoke/formal output.

PA and C start from the same authenticated official weights, not previous models.
Smoke updates are isolated under this directory and never used as formal weights.
The formal Mono process reloads epoch 10 again after the smoke succeeds.

## Audit and execution

config/ contains derived single-GPU runtime configs; original config/ is untouched.
Mono's original config/source/initialization files are retained with new companion
single-gpu-config.json, single-gpu-source.json and initialization-single-gpu.json.
Every epoch still saves model weights. Full optimizer/scheduler/scaler state is
saved on the first new epoch, every tenth epoch, and the final epoch.

Three compiled full-frame smokes must complete and round-trip their checkpoints
before approved.json enables any formal parallel run. launch.json includes the
verified completed reuse-off checkpoints and the migration stop record.

Persistent session: stereo-three-parallel-20260922.
Entry point: launch_parallel.py; it holds the shared pipeline.lock.
Controller log: ../logs/parallel-controller-20260922.log.
Formal logs: ../logs/parallel-formal-<model>-on-20260922.log.
Actual commands and GPU bindings are recorded beside logs as .command.json.
The global queue-status.json lists all three processes; results/<name>/status.json
is authoritative for each model's epoch and update count.

GPU permission loss is still an external failure condition. The controller does
not bypass access restrictions or automatically restart interrupted training.

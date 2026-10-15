# Stereo server-sync merge review — 2026-10-15

## Inputs and recovery

- Local branch: `codex/stereo-oidn-rig-replay-data`, pre-merge HEAD `96e123f41c88a28c5edaa01d457a8580a9f5afce`.
- Incoming: `server-sync/stereo-20261015`, `5180ad3a22ac3b7bd2e6e6562b70c92c1d517d5f`.
- Common ancestor: `401683459c6abec3fb34bf8f6c2ea1f4fb8f9345`.
- Recovery ref: `backup/pre-server-sync-stereo-20261015`.
- Method: true two-parent merge, no reset, directory replacement or historical patch replay. Four pre-existing untracked benchmark/report scripts remain untouched and uncommitted.

## Already present on both sides

The server originally received patches with `git apply`, then committed a source
snapshot; differing commit IDs do not imply missing fixes. Compare file contents,
not just `git cherry` output.

| Local commit | Content classification |
|---|---|
| `9b4d5e4` | PA implementation already present; `models.py` remains identical. Registry, initialization, training and tests have additional server changes. |
| `a433bef` | Zero-angle directional-light fix: both touched files identical at the compared tips. |
| `675ae08` | PT/ReSTIR light, accumulation and synchronization fixes: all 20 touched files identical. |
| `89c2127` | Sobol/runtime fixes: all 7 touched files identical. |
| `c234cec` | MASK support: all 19 touched files identical. |
| `96e123f` | Rig-specific MASK regression adaptation: both touched files identical. |

The local history and MASK adaptation are retained as first-parent ancestry.
The three textual conflicts in `oidn_weights.py`, `test_evaluate_projection.py`
and `test_preactivation_h4_h2.py` were resolved by retaining PA and adding SCF /
explicit external-weight-path support, not by dropping either implementation.

## Server additions accepted

- DDP rank/device setup, distributed sampler/logging, rank-zero checkpoint writes,
  gradient accumulation and resume-distribution contracts.
- Repository-local PA-V/W/VW, SCF geometry/model, warp-concat and direct-concat
  constructors, plus model tests and frozen-source parity tools.
- FP32 geometry-transfer policy under AMP. This intentionally changes the old
  mixed-precision transfer policy; it is not a claim of identical AMP numerics.
- Explicit device CLI override and multi-device capture queues.
- Ten-scene D1 plan: 160 states, B/C reuse modes, two seeds, 640 samples; excludes
  classroom and includes a capacity pilot. No saved profile or dataset was changed.
- 857 inventoried experimental source/config/report files, retained as an inert
  source archive. No controller, launcher, watcher or scheduler was started.

## Review fixes included in the merge

1. SCF must not be prepended to legacy `MODEL_IDS`: that broke default model order,
   checkpoint selection and odd-resolution PA geometry contracts. Preserve the
   existing CLI/NPZ/ONNX list; expose SCF through `ALL_MODEL_IDS` and the separate
   server-model API. Add a regression for this boundary.
2. Replace the server-only generator default `(0,2)` with portable `(0,)` and an
   explicit `--devices 0,2` override. All generated profiles and the manifest use
   the selected indices. Existing server snapshots retain their original values.
3. Freeze archive bytes with `.gitattributes` (`-text`) so Windows autocrlf cannot
   invalidate inventory hashes. Export uses UTF-8/LF and slash-normalized mapped
   destinations; the helper tests now use host-absolute temporary paths.
4. Make real-weight SCF acceptance explicit: missing requested weights still fail;
   an unconfigured external-weight check is visibly skipped, never called passed.
5. Add a C++ options regression proving CLI device selection replaces presets.

## Validation performed locally

- Windows MSVC Release build passed, using the existing build configuration.
- CTest: **11/11 passed**, including MASK, options and capture contract checks.
- Active Python suite only (`research/stereo_oidn/tests`): **474 passed, 59 skipped**
  with Python 3.12 / torch 2.8.0+cpu / numpy 2.1.3 / pytest 8.3.3.
- Archive verify: **857/857 inventory file hashes matched**.
- Archive integrity/export safety unit tests: **3 passed**.
- Static AST parsing: **255 archived Python files parsed without execution**.
- Full CPU suite was run after fixing the SCF compatibility failures; tests use
  synthetic fixtures and temporary outputs, not historical training directories.

## Not certified

No production training, multi-rank NCCL run, Vulkan GPU regression, CUDA/native
inference or ONNX export was performed. External official weights were unavailable,
so official-weight acceptance and nine-family real-weight snapshot parity are
skipped, not validated. The local GPU was already in use. Historical controller
portability, actual checkpoint quality and full dataset reproducibility remain
separate tasks. Server integration-report.json describes the original server run,
not this local validation.

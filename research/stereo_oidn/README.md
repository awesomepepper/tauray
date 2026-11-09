# Tauray Stereo OIDN research pipeline

服务器迁移前请先读：[代码同步与训练／测试复现边界（2026-11-09）](docs/server_sync_20261109.md)。
最新 Git 源码不包含全部实验运行脚本、数据、权重和部署环境。

中文总览：[降噪方法、Unicode 流程图、训练与推理优化](docs/denoising_methods_overview_zh.md)
（2026-11-05 源码／实验记录快照；包含后续服务器实验，历史协议请与下文区分）。

This directory is the reproducible Python side of the Stereo OIDN study and
its controlled architecture ablations. It keeps renderer sample
reuse and denoiser coupling as two independent factors, so every report
contains the four cells `reuse off/on × mono/stereo`.

The four formal model IDs are:

- `mono`
- `decision`
- `adapter-h4`
- `centered-trunk-h4-splat`

`centered-trunk-h2-splat` is a registered split-depth ablation. It uses the
same data split as the H/4 model but is only trained or evaluated when selected
explicitly or through `configs/split_ablation.json`; it never satisfies or
expands the four-model formal gate.

`centered-trunk-h4-fast-splat` is a separate, nonformal speed ablation. It
retains the H/4 center trunk and full symmetric center estimator, but replaces
the expensive 289-channel return suppressor with a five-statistic gate and a
narrower 48→64→96 local projection. Its checkpoint identity and authenticated
model configuration are intentionally incompatible with the formal H/4 model.

`centered-trunk-h4-h2-splat` is the nonformal **Centered Stereo-OIDN H4→H2**
baseline. It performs correspondence, depth-aware splatting, importance
fusion, and learned suppression at H/4, keeps the center decoder shared through
H/2, and gathers its complete 64-channel H/2 feature into both eyes. It is the
primary topology for measuring the value of delayed branching without adding
an information bottleneck.

`centered-trunk-h4-h2-compact-splat` is the optional **Centered Stereo-OIDN
H4→H2-C** performance variant. It keeps the same topology but inserts a learned
64→16 transfer projection before the H/2 gather. The shared H4→H2
implementation accepts any `transfer_channels` value from 1 through 64: the
uncompressed identity selects 64 and uses `Identity`, while compact variants
select a value below 64 and explicitly opt into the transport bottleneck.
Existing 16-channel checkpoints retain their model identity and state layout.

### Centered Stereo-OIDN H4→H2-PA (Pre-Activation)

`centered-trunk-h4-h2-pa-splat` is a separate, uncompressed architecture.
It centers at H/4 and shares only the **linear center-input term** of
`dec_conv2a` at H/2. Its 64-channel transfer contains signed preactivations,
not post-ReLU features. Each eye adds its own 3×3 `pool1` term and the bias
before the first ReLU, then executes `dec_conv2b` and the full-resolution tail.
There is no random 1×1 `eye_fusion` layer or compression projection.

For center feature Z, eye skip P, return gather G, and geometry-gated g:

```text
A_center = conv(upsample(Z), W2a[:, :96], bias=None)
A_eye    = conv(P, W2a[:, 96:], bias=b2a) + g * G(A_center)
H2_eye   = ReLU(conv(ReLU(A_eye), W2b, bias=b2b))
```

Both slices remain views of the original `mono.dec_conv2a.weight` parameter;
all 32 official OIDN tensors load through the existing strict initializer.
The 13 stereo-only tensors contain 80,459 parameters. Center fusion and the
H/4 suppressor are unchanged from H4→H2 to isolate the architectural change
(including the existing clamped suppression-strength parameterization).
The model has a distinct architecture hash, strict checkpoint identity, and
canonical warm-start component. Existing H4→H2 / H4→H2-C weights are unchanged
and cannot be resumed directly as PA checkpoints.

Training/evaluation/export select `--model-id centered-trunk-h4-h2-pa-splat`.
For a fresh training run, use the existing dataset configuration and
`--initial-weights <official rt_hdr_calb_cnrm.tza>`; the standard training path
requires authenticated official initialization. Backbone parameters train
unless the selected configuration explicitly freezes them. The canonical
warm-start tool remains a separately configured frozen-backbone experiment.
The native executor supports FP32/FP16, channels-last, and the existing fused
splat/gather kernels, with signed transport and bias applied exactly once.

At identical coordinates with g=1, the split H2 block is numerically equivalent
to OIDN's original H2 block. This does **not** imply full-model mono equivalence:
centering changes features, convolution does not generally commute with a warp,
and g=0 removes the deep center term instead of restoring a mono trunk.
The H2 convolution MAC reduction versus two independent OIDN H2 blocks is 25%
(38.221 vs 50.961 GMAC for two 1280×720 eyes), excluding routing and the rest
of the network. It does more H2 work than the old late-1×1 design. Actual frame
time and quality require new training and a matched benchmark; PA has not yet
been promoted or demonstrated to preserve denoising quality.

The earlier `centered-h8-h16-splat` and `centered-h8-h16-exact` models remain
implemented with their original checkpoint identities. The exact model is an
offline exact-center quality diagnostic. Neither legacy centered model is
trained, evaluated for promotion, or exported as part of the new formal set.

The centered-trunk models split one official balanced OIDN U-Net into shared
eye-space front and back stages around a single centered deep trunk:

- H/4: each eye runs `enc_conv0..enc_conv2` through `pool2`; one centered
  trunk runs `enc_conv3..enc_conv5b` and `dec_conv4a..dec_conv3b`; each eye
  retains its H/2 `pool1` and full-resolution input skips for
  `dec_conv2a..dec_conv0`.
- H/2: each eye runs `enc_conv0..enc_conv1` through `pool1`; one centered
  trunk runs `enc_conv2..enc_conv5b` and `dec_conv4a..dec_conv2b`; each eye
  retains only its full-resolution input skip for `dec_conv1a..dec_conv0`.
- H4→H2: the H/4 entry and center trunk match H/4, but the center decoder
  additionally runs the 96→64→64 H/2 block without an eye-space skip. The full
  64-channel feature returns to both eyes; an H/4 scalar gate is
  nearest-upsampled and intersected with H/2 renderer geometry before the
  retained per-eye `pool1` and center feature are projected to 64 channels.
- H4→H2-C: optionally inserts a 64→`C_t` projection before the same H/2 return;
  the registered compatibility checkpoint uses `C_t=16`.

In normal stereo inference, the eye-space stages run with batch `2B` and the
center trunk runs once with batch `B`. Target-only and source-only diagnostics
may intentionally run two isolated center latents with batch `2B`. Each eye is
forward-splatted independently with a hard depth winner. Renderer splat,
safety, and risk masks are hard upper bounds on learned importance. A
swap-symmetric importance network and zero-initialized center residual fuse the
observations. On return, a zero-strength ReZero suppressor selects the centered
feature wherever geometry is valid and a shared shallow local projection at
invalid, occluded, or high-risk locations. Debug/training forwards additionally
emit the local-only output for the fallback loss; ordinary inference decodes
each eye only once.

Four additional composition families are registered without changing that
formal set:

- A+B: `decision-adapter-h4`;
- A+C: `decision-centered-h8-h16-splat`;
- B+C: `adapter-h4-centered-h8-h16-splat`; and
- A+B+C: `decision-adapter-h4-centered-h8-h16-splat`.

The three families containing C also have explicit `-exact` checkpoint IDs in
place of `-splat`. These are offline center-camera upper bounds, not three more
architecture families. Thus the registry contains four requested composition
architectures but seven composition checkpoint identities.

Composition is not implemented as a blind A→B→C chain. One immutable native
Mono-OIDN encoder/decoder snapshot feeds every branch. B forms an H/4 feature
candidate; C independently computes H/8 and H/16 centered residuals from the
native snapshot and adds them to that candidate; A computes its target-only
experts and route probabilities from the native decoder, then applies them on
top of the B/C feature base. This prevents a feature already transferred by B
from recirculating through C or becoming source-eye expert RGB in A. Every
branch has a scalar ablation enable, so disabling it strictly reduces the graph
to the corresponding registered submodel.

## Environment

The project is locked to Python 3.12.  Create a project-local environment from
this directory and install the exact dependency set:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.lock
python -m pip install -e . --no-deps
```

`requirements.lock`, `pyproject.toml`, `.python-version`, and every run manifest
record the intended interpreter/dependency contract.  Do not load `.pt` or
`.pth` files: checkpoints are weights-only `.safetensors` with a hashed JSON
sidecar.

The Windows lock selects the PyTorch 2.5.1 CUDA 12.4 wheel explicitly. Formal
training must report `torch.cuda.is_available() == True`; the CPU wheel is
supported for tests and export diagnostics only, not for the production run.

## Official OIDN initialization

Every fresh training run fine-tunes the same pinned official OIDN 2.5.1
balanced RT clean-aux checkpoint; random initialization is not a supported
training path.  The selected archive is `rt_hdr_calb_cnrm.tza` because Tauray
captures noise-free G-buffer albedo/normals and its native OIDN baseline sets
`cleanAux=true`.  The registry entry is fixed to:

- OIDN commit `6602ee2ca38a1a2a02135beed8f6e68eed630180`;
- `oidn-weights` commit `28883d1769d5930e13cf7f1676dd852bd81ed9e7`;
- 1,841,160 bytes; and
- SHA-256 `d0057057bd76c64e3e67b449728ef8f4fd2f11ccfb74c1e59b9d50dafd50ee0e`.

Obtain the archive from the pinned [official OIDN weights URL](https://media.githubusercontent.com/media/RenderKit/oidn-weights/28883d1769d5930e13cf7f1676dd852bd81ed9e7/rt_hdr_calb_cnrm.tza)
and pass its local path through `--initial-weights` (or
`TAURAY_STEREO_OIDN_WEIGHTS`).  The loader never downloads a file and rejects
an LFS pointer, wrong digest, wrong TZA schema, or anything other than the exact
32/32 balanced U-Net tensors.  Mono loads those tensors at the model root;
each stereo model loads them into its shared `mono` backbone while preserving
all stereo-only parameters bit-for-bit.  A resume inherits and authenticates
the checkpoint lineage and therefore must omit `--initial-weights`.

OIDN and its trained weights are distributed under Apache-2.0.  See
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for attribution.

## Data contract

The primary capture path is Tauray's synchronous Stereo OIDN stage.  Each
selected displayed frame writes left/right `beauty`, `albedo`,
`shading_normal`, `flat_normal`, `depth`, `material`, exact `surface_key.u32`,
and sampling `confidence`, plus the actual camera matrices.  These values are
captured after stereo reuse and before WSKP/tonemapping.  The old static
`prepared/aov` layout remains readable only for historical experiments and is
marked `legacy_prepared_aov` in the dataset manifest.

The preprocessing geometry is computed once for each scene/seed/frame and
shared by the reuse-off and reuse-on sample.  Preprocessing verifies that
depth, normals, material, surface keys, and cameras are identical across that
pair.  Its correspondence archive contains:

- continuous source UV;
- four bilinear weights and four independently validated taps;
- weights renormalized over accepted taps;
- a conservative hard mask requiring all four taps;
- coverage, geometric confidence, `stereo_safe_mask`, and `risk_mask`;
- half-disparity forward splats; and
- exact eye↔center maps when an offline center job exists.

Tap validation uses actual depth/camera reconstruction, exact surface keys,
flat-normal agreement, roughness agreement, and a world-space pixel-footprint
test. Synchronous eye material comes from the G-buffer as `[metallic, roughness,
ior_ratio*0.25, transmittance]`; transmission is a hard veto while a nonzero IOR
alone is not. The offline center uses the dedicated `gbuffer-material` producer
and records the same logical `material` channel layout. `stereo_safe_mask`
is a binary hard allow, while `risk_mask` carries the
single continuous `(1-confidence)` attenuation used by the model. `surface_key.u32`
is parsed as a 96-byte little-endian header followed by
two uint32 channels; it is never converted through floating point.

Exact centering never adds a third runtime eye.  The runner launches a separate
one-eye Tauray feature job at the true midpoint camera and seals its world
position, world-space flat normal, material, surface key, and camera manifest. Smoke and formal
profiles both request this job.  A capture without it may train/evaluate the
splat path but the exact model must not be claimed as available.

Public model I/O is linear HDR with unity exposure and no autoexposure.
Immediately before the network, color uses the normalized OIDN v2.5.1 PU2
transfer. `peak_luminance=100` is retained only as the compatibility setting
that gives the PU helper a multiplier of one; it is not a scene luminance
claim. Albedo is finite/clamped to `[0,1]`. Normals are finite, unitized (or
zero), clipped to `[-1,1]`, then uniformly mapped to `[0,1]`, so a zero/invalid
normal becomes `0.5`. Transformed color and training targets clamp at PU=1, as
in OIDN preprocessing. The core predicts normalized PU2; inference clamps only
negative predictions before inverse PU, preserving legitimate HDR values above
PU=1 instead of saturating them at 65,504. The public path therefore returns
non-negative linear HDR. This contract is embedded in
checkpoints and ONNX export manifests.

The public forward path pads the image and every geometry field together to a
multiple of 16, materializes only the conservative geometry levels consumed by
the selected model, then crops the output back to the requested size. Odd
dimensions and the formal 360×640 resolution therefore use the same geometry
convention as aligned crops.

## Commands

After activating the environment, run pipeline commands from the Tauray
repository root; the bundled profile paths are repository-relative. All
operations use one fixed CLI:

```powershell
stereo-oidn capture --config smoke --repo C:\code\tauray-stereo-oidn-three-paths
stereo-oidn preprocess --capture-manifest <capture.json> --output-root <dataset>
stereo-oidn train --config smoke --dataset-manifest <dataset.json> --model-id mono --initial-weights <rt_hdr_calb_cnrm.tza>
stereo-oidn evaluate --config smoke --dataset-manifest <dataset.json> --checkpoint <weights.safetensors> --model-id mono
stereo-oidn export --config smoke --checkpoint <weights.safetensors> --model-id mono --output <model.onnx>
```

Training output roots contain the safe `{model_id}` placeholder, so changing
`--model-id` cannot overwrite another registered model. A complete formal
comparison can train all four formal IDs and evaluate them in one invocation
using the checkpoint list already present in `configs/formal.json`:

```powershell
$models = @(
  "mono",
  "decision",
  "adapter-h4",
  "centered-trunk-h4-splat"
)
foreach ($model in $models) {
  stereo-oidn train --config formal --dataset-manifest <dataset.json> --model-id $model --initial-weights <rt_hdr_calb_cnrm.tza>
}
stereo-oidn evaluate --config formal --dataset-manifest <dataset.json>
```

The split-depth ablation trains H/2 explicitly and compares it directly with
the formal H/4 checkpoint without enabling the formal four-model gate:

```powershell
stereo-oidn train --config split-ablation --dataset-manifest <dataset.json> --model-id centered-trunk-h2-splat --initial-weights <rt_hdr_calb_cnrm.tza>
stereo-oidn evaluate --config split-ablation --dataset-manifest <dataset.json>
stereo-oidn export --config split-ablation --model-id centered-trunk-h2-splat
```

The CUDA benchmark for the compatible centered variants and Mono uses
interleaved, rotating execution order so no model systematically benefits from
GPU boost or allocator warm state. It writes authenticated JSON plus CSV and
Markdown frame-time tables:

```powershell
python tools/benchmark_stereo_oidn_h4_fast.py --mono-checkpoint <mono.safetensors> --c1-checkpoint <c1.safetensors> --fast-checkpoint <fast.safetensors> --h4-h2-checkpoint <h4-h2.safetensors> --compact-checkpoint <h4-h2-compact.safetensors> --output <timing.json>
```

The sealed Kitchen overfit schedule can train the uncompressed H4→H2 baseline
or its H4→H2-C performance variant without modifying the seven-model or C1
roots:

```powershell
python tools/run_stereo_oidn_c1_overfit.py all --model-id centered-trunk-h4-h2-splat
python tools/run_stereo_oidn_c1_overfit.py all --model-id centered-trunk-h4-h2-compact-splat
python tools/report_stereo_oidn_seven_overfit.py all --root G:\stereo-oidn-kitchen-720p-h4-h2-overfit --include-c1 --include-h4-h2
python tools/report_stereo_oidn_seven_overfit.py all --root G:\stereo-oidn-kitchen-720p-h4-h2-compact-overfit --include-c1 --include-h4-h2-compact
python tools/report_stereo_oidn_seven_overfit.py all --root G:\stereo-oidn-kitchen-720p-h4-h2-overfit --include-c1 --include-h4-h2 --include-h4-h2-compact
```

The native-inference benchmark compares eager FP32, native FP32, and native
FP16 for either H4→H2 transfer identity in three-way rotating rounds. Inputs
are already resident on the GPU; CUDA-event latency covers geometry
preparation, input precision and layout conversion, network execution, PU
decoding, and cropping. Dataset PU
encoding and auxiliary normalization stay outside the timed region. The JSON
includes every timed round, per-pair and aggregate statistics, HDR and PU
parity with a fail-closed quality gate, and the actual custom-kernel load
status:

```powershell
python tools/benchmark_stereo_oidn_native.py --dataset <dataset.json> --model-id centered-trunk-h4-h2-splat --checkpoint <h4-h2.safetensors> --output <timing.json> --stereo-kernels required
python tools/report_stereo_oidn_native_timing.py --ct64 <h4-h2-native-timing.json> --ct16 <h4-h2-compact-native-timing.json> --output <comparison.json>
```

Use `--stereo-kernels disabled` to isolate the fused cuDNN graph while retaining
the reference PyTorch splat/gather implementation. `auto` falls back when the
extension cannot be loaded, whereas `required` fails closed so a custom-kernel
result cannot be mislabeled. The benchmark is intentionally locked to one
1280x720 stereo pair per call. FP16 activations retain FP32 grids, depths,
masks, z-buffer accumulation, and small-support center normalization.

Composition checkpoints use the same command and data manifest, for example:

```powershell
stereo-oidn train --config formal --dataset-manifest <dataset.json> --model-id decision-adapter-h4 --initial-weights <rt_hdr_calb_cnrm.tza>
```

They are intentionally absent from `configs/formal.json` until their smoke
training, evaluation, and ONNX parity gates pass; registering a model ID does
not silently expand or invalidate the ongoing four-model formal study.

For checkpoints outside the configured locations, repeat `--checkpoint` with
an explicit tag, for example `--checkpoint mono=<mono.safetensors>` plus
`--checkpoint adapter-h4=<adapter.safetensors>`. Multiple untagged paths are
rejected so checkpoint ordering cannot silently change model identity.

Training authenticates the dataset manifest and every unique train/validation
NPZ before optimization. Formal evaluation likewise requires
`verify_hashes=true` and authenticates its split before inference. The formal
bootstrap requires at least three paired scene units for every stereo
model × reuse cell; an undersized comparison fails instead of producing a
degenerate promotion decision. Centered exact/splat runs also preflight both
forward and return maps, so legacy archives missing `center_to_eye_*` cannot be
reported as a centered model through a silent mono fallback.

`capture` delegates to `tools/run_stereo_v21_experiment.py capture`.  Existing
`prepare/run/analyze/report/all` actions and `stereo_v21_*.json` profiles retain
their old behavior.  New profiles are `data/experiments/stereo_oidn_smoke.json`
(512 spp references) and `stereo_oidn_formal.json` (16,384 spp references).
The formal profile uses 18 static scenes and eight noisy seeds; the deterministic
70/15/15 scene split produces 12 train, three validation, and three held-out
test scenes while keeping the render count close to the original five-scene
profile. Its recorded split seed is `20260027`; pass
`--split-seed 20260027` to formal preprocessing so the held-out scenes remain
`bathroom`, `cornell-caustic`, and `kitchen`.

The dataset split unit is the scene, never a frame or seed.  Training supports
cross-eye dropout and hard-mask erosion, and logs those values in every
checkpoint. Every epoch also writes a pickle-free safetensors/JSON companion
containing AdamW, loader/global RNG, history, and best-score state; resume
rejects a changed model ID, dataset hash, or input contract. Evaluation writes
`metrics.csv`, `summary.json`, and `report.md`;
paired bootstrap first aggregates paired deltas by scene.  ONNX exports expose
geometry maps as named graph inputs, run mandatory ONNX Runtime parity by
default, and record median/p95 latency.  `--skip-parity` exists only for an
explicit diagnostic export and is recorded as skipped.

Centered-trunk checkpoints additionally bind the split scale, routing scale,
center-trunk scales, and retained local-skip scales in their hashed model
configuration. The fast H/4 consumer also requires and verifies that complete
configuration hash. H/2, formal H/4, fast H/4, and legacy centered identities
are not interchangeable.

Every Decision-containing model reports a reference-only best-hard-route
diagnostic over its four target-eye candidates. It is not a bound on the
learned soft mixture and is deliberately excluded from bootstrap and promotion
decisions.

## Acceptance gates

Before treating a formal run as usable, verify:

1. every manifest hash and source-file hash passes;
2. no scene appears in more than one split;
3. every sample has a reuse-off/on mate;
4. reuse-independent geometry validation passes;
5. all four grid cells contain measurements;
6. paired bootstrap reports scene-unit confidence intervals;
7. the exported graph retains every required geometry input;
8. ONNX Runtime parity passes; and
9. every checkpoint proves the same pinned official clean-aux initialization
   lineage; and
10. p95 deployment latency meets the configured device gate, when one is set.

## Server source integration (2026-10-15)

See [server integration](docs/server_integration.md) for model APIs and tests,
and [versioned experiments](../server_experiments/README.md) for the original
training/evaluation entry points, configurations and frozen source inventories.
Historical jobs require relocation and fresh preflight; they are not auto-started.

# Residual Experts OIDN training data

Each training sample contains four aligned floating-point RGB images:

| Field | Content | Stored shape/domain |
|---|---|---|
| `color` | Noisy low-SPP **beauty**, before denoising/tonemapping | `[3,H,W]`, nonnegative linear HDR |
| `albedo` | Clean material reflectance AOV | `[3,H,W]`, `[0,1]` |
| `normal` | Clean shading-normal AOV | `[3,H,W]`, signed unit vectors; zero background allowed |
| `target` | Independently sampled high-SPP beauty reference | `[3,H,W]`, same linear HDR units as color |

The network input is `[B,9,H,W]` after the loader applies OIDN PU2 to color,
clamps albedo, and normalizes/remaps signed normals. Keep the files in their
original linear/signed domains; do not pre-encode PU2 or normals to `[0,1]`.
The target is encoded internally for `0.16 L1 + 0.84 MS-SSIM` training. Experts
and routing learn from this reconstruction objective; no expert/router labels
are required. Depth, material IDs, surface keys, camera matrices, correspondence,
the second eye and stereo reuse pairs are unnecessary.

The pinned initialization is OIDN 2.5.1 **cleanAux**. Thus auxiliary AOVs must
be clean, not low-SPP noisy estimates. Declare either world-space or camera-space
normals and use that convention consistently at training and inference.

Color and target must depict the same camera, frame, object transforms, lighting,
exposure and pixel sampling convention. Generate reference with an independent
seed; changing the seed alone does not prove independence if the renderer shares
sample streams. The importer checks the declared seeds differ, reference SPP
exceeds noisy SPP, and image shapes/ranges/finiteness match. Camera alignment,
clean-AOV semantics and true convergence must be checked at capture time.

Use noise characteristics that match deployment (e.g. Path Tracer or ReSTIR,
the intended low-SPP settings, temporal reuse settings), with multiple independent
noisy seeds and varied scenes/materials. A 512-SPP reference is suitable for an
initial smoke experiment; 16384 SPP with a second independent reference seed
is the existing research validation target. Inspect convergence in difficult
glossy/caustic areas instead of treating a nominal SPP as proof of a clean target.
Tone-mapped PNG/JPEG and WSKP demodulated color `Beauty/Aeff` are not beauty inputs.
Existing WSKP files require semantic verification before reuse.

## Native single-view import

Provide RGB EXR or CHW floating-point NPY files and an editable JSON image list.
Paths resolve relative to the JSON file. EXR uses its first RGB channels (alpha
is ignored); NPY is explicitly channel-first. Example of one record:

```json
{
  "schema": "tauray.residual-experts-oidn.images.v1",
  "radiometric_domain": "linear_hdr",
  "clean_aux": true,
  "normal_space": "world",
  "exposure_convention": "unity_linear_exposure_no_autoexposure",
  "samples": [
    {
      "id": "kitchen-frame0-seed17",
      "scene": "kitchen",
      "split": "train",
      "frame": 0,
      "seed": 17,
      "reference_seed": 9001,
      "spp": 1,
      "reference_spp": 16384,
      "color": "kitchen/beauty-17.exr",
      "albedo": "kitchen/albedo.exr",
      "normal": "kitchen/normal.exr",
      "target": "kitchen/reference-9001.exr"
    }
  ]
}
```

Add other scenes with `validation` and `test` splits for a real experiment.
Alternatively omit `split` on **every** record to allocate whole scenes using
the preprocess ratios and seed. With few scenes, explicitly set splits;
automatic ratios can leave validation/test empty. Never put crops, frames,
seeds, or the two views of one scene in different splits. The importer rejects
explicit scene leakage before writing arrays.

From the repository root with the project Python environment active:

```powershell
python -m stereo_oidn preprocess --single-view-manifest C:/data/images.json --output-root result/residual-experts-oidn/dataset --patch-size 256
python -m stereo_oidn train --config residual_experts --device cuda --initial-weights F:/stereo-oidn-formal/official/oidn-2.5.1/rt_hdr_calb_cnrm.tza
python -m stereo_oidn train --config residual_experts --model-id mono --device cuda --initial-weights F:/stereo-oidn-formal/official/oidn-2.5.1/rt_hdr_calb_cnrm.tza
python -m stereo_oidn evaluate --config residual_experts --device cuda
python -m stereo_oidn export --config residual_experts
```

Use the locally installed package (`pip install -e research/stereo_oidn --no-deps`)
or set `PYTHONPATH` to this checkout's `research/stereo_oidn` directory, especially
when borrowing another worktree's Python executable. Config paths above resolve
relative to the current directory. The supplied profile uses 20 epochs with no
step cap; these are starting settings, not a tuned quality result. Both models
start from the same authenticated official weights. Set `training.freeze_mono`
to true only when intentionally testing fixed-backbone experts.

Patch extraction applies identical coordinates to all four images. The final
patch is anchored to each image edge, so boundary patches can overlap. Scene
splits precede extraction. Omit `--patch-size` to retain full images (useful for
full-frame evaluation). Images in one batch must have the same dimensions;
batch size 1 supports variable dimensions, and odd dimensions are padded/cropped
at the network boundary. The output directory must be empty. Source image hashes,
source JSON hash, crop coordinates, seeds and sampling metadata are sealed in
the dataset manifest; each NPZ has its own checksum.

To resume, increase `training.epochs` in a copy of the profile and pass
`--resume .../last.safetensors` without `--initial-weights`. The dataset hash,
architecture and optimizer/RNG state are authenticated. To evaluate a separate
full-frame dataset, pass its `--dataset-manifest` explicitly. The evaluation
report records that dataset hash and per-image timing, compares `no-denoise`,
trained `mono`, and `residual-experts-oidn`, and bootstraps differences by scene.
Single-view reports have no binocular metrics or stereo promotion decision.
Their existing NumPy MS-SSIM diagnostic uses global per-scale statistics in PU2;
it is distinct from the windowed PyTorch training loss. Train-set smoke metrics
or overlapping crop counts must not be interpreted as held-out scene evidence.

## Existing data and environment checked on 2026-09-09

- The sibling worktree's Python environment is Python 3.12.10 with
  PyTorch 2.5.1+cu124; CUDA is available on an NVIDIA RTX 4070 Ti. NumPy,
  OpenEXR, safetensors, ONNX and ONNX Runtime import successfully.
- Pinned official weights exist at
  `F:/stereo-oidn-formal/official/oidn-2.5.1/rt_hdr_calb_cnrm.tza`.
- `F:/stereo-oidn-formal/dataset/dataset_manifest.json` declares 9216 stereo
  records, 18 scenes (12 train / 3 validation / 3 test), 640x360 resolution
  and 16384-SPP references. Existing stereo training remains supported: two
  images are batched independently for Residual Experts OIDN. This inventory
  is not a full archive-integrity or reference-convergence audit; the trainer
  authenticates selected archives before optimization.
- The small rig-replay dataset under
  `C:/code/build-tauray-stereo-oidn-rig-replay-data/rig-replay-smoke-final-dataset`
  declares 32x24 images and a **1-SPP reference**. It is a capture plumbing test,
  not usable evidence for denoising quality.

This change adds a direct geometry-free dataset path and a matched mono control;
it does not produce a new full rendering dataset or establish a trained model's
quality improvement.

Verification: the full regression suite passed 512 tests. After adding EXR and
CUDA coverage, the single-view test module passed all 14 tests. Its end-to-end
test uses the real pinned official archive on both CPU and CUDA, synthetic
17x19 floating-point images with disjoint scene splits, one-step training of
both models, Residual Experts OIDN optimizer/RNG resume, and held-out evaluation.
This is a functionality smoke test, not a convergence or rendering-quality run.

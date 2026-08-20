# WSKP models

These files are RepVGG-fused versions of the pretrained checkpoints from
Rendering-at-ZJU's *Real-time Monte Carlo Denoising with Weight Sharing Kernel
Prediction Network* implementation. They are loaded directly by Tauray's
Vulkan compute WSKP stage; PyTorch is not needed at runtime.

Use a model with:

```
tauray scene.glb --denoiser=wskp --wskp-model=data/wskp/classroom.wskp
```

`kitchen-extended-restir-temporal-v5.wskp` is a 60-frame same-scene
`kitchen_extended` overfit trained from Tauray ReSTIR PT plus the
WSKP-compatible temporal accumulation signal. Use it at 1 spp with renderer
accumulation disabled and the matching temporal contract:

```powershell
build\tauray.exe scene.glb `
  --renderer=restir `
  --denoiser=wskp `
  --wskp-model=data\wskp\kitchen-extended-restir-temporal-v5.wskp `
  --wskp-input=bmfr-albedo-removed `
  --wskp-output=full `
  --wskp-temporal=on `
  --wskp=0.0009,0.04,0.2,0.001 `
  --restir.demodulated-output=off `
  --accumulation=off
```

Its exact training, dataset, renderer, export, and Vulkan-parity provenance is
stored in the adjacent JSON file.

Regenerate a model from a trusted, zip-based PyTorch checkpoint with:

```
python tools/export_wskp.py checkpoint/model.pt data/wskp/model.wskp
```

The temporal rejection thresholds used by the original BMFR preprocessing are:

| Model | Position squared | Normal squared |
|:--|--:|--:|
| `classroom` | 0.0100 | 1.00 |
| `livingroom` | 0.0009 | 0.04 |
| `san-miguel` | 0.0009 | 1.00 |
| `sponza`, `sponza-glossy`, `sponza-moving-light` | 0.0016 | 0.25 |

Set them with `--wskp=<position-squared,normal-squared,0.2,0.001>`.
The defaults match `classroom.wskp`. Temporal-input WSKP models must be used at
1 spp with Tauray's renderer accumulation disabled; the WSKP stage performs
the model-side temporal accumulation itself.

The source implementation and supplied checkpoints are licensed under the MIT
license; see `LICENSE` in this directory.

# Tungsten MR-WSKP models

This directory is the default location for models used by
`--denoiser=mrwskp` (also accepted as `--denoiser=tungsten-mrwskp`). The
bundled `kitchen-restir-1spp-overfit.mrwskp` is the default model. It uses the
paper's 64-spp Tungsten architecture, retrained as a 60-frame same-scene
kitchen overfit for 1-spp Tauray ReSTIR inputs and 16384-spp PT targets. Its
full provenance and checksums are in the adjacent JSON file.

Other trained checkpoints must use the `TungstenMRWSKP` architecture from the
companion `weight-sharing-kernel-prediction-denoising` checkout at commit
`68cf4a5`, or an equivalent state-dict layout.

Export a checkpoint with PyTorch available:

```powershell
python tools\export_mrwskp.py `
  C:\path\to\checkpoint.pt `
  data\mrwskp\custom.mrwskp
```

Then run it as a peer ReSTIR denoiser:

```powershell
build\tauray.exe scene.glb `
  --renderer=restir `
  --denoiser=mrwskp `
  --restir.demodulated-output=auto `
  --accumulation=off
```

## Runtime contract

- effective albedo `Aeff`: raw first-hit albedo only when every channel is
  greater than `0.001`; otherwise `(1, 1, 1)`, matching the training capture;
- predictor channels: Tungsten-Filmic full color (3), `Aeff` (3), encoded world
  normal (3), and per-frame normalized device depth (1);
- filtered signal: full linear HDR color divided by `Aeff + 0.01`;
- architecture: five 48-channel encoder levels, five transposed-convolution
  decoder levels, and prediction heads at full, half, and quarter resolution;
- reconstruction: shared 3x3 and 5x5 kernels followed by the paper's
  coarse-to-fine low-frequency replacement;
- temporal state: none. This is the spatial 64-spp Tungsten variant.

The albedo offset can be changed with `--mrwskp.albedo-epsilon`, but it must
match the value used to prepare training irradiance and targets. The default is
`0.01`. `--mrwskp.effective-albedo-threshold` controls the separate raw-albedo
threshold used to construct `Aeff`; its default `0.001` must match the dataset
capture setting.

The `.mrwskp` file stores fixed architecture metadata followed by 287,343
little-endian float32 parameters. Tauray validates every layer shape and offset
before allocating GPU resources. Convolution and transposed-convolution weights
use one output-major `[out, in, 3, 3]` layout; the exporter converts PyTorch's
transposed-convolution tensors automatically.

Architecture references:

- [MultiResolutionKernelPredictionCNN](https://github.com/xmeng525/MultiResolutionKernelPredictionCNN)
- [Real-time Monte Carlo Denoising with Weight Sharing Kernel Prediction Network](https://doi.org/10.1111/cgf.14338)

# Tungsten MR-WSKP models

This directory is the default location for models used by
`--denoiser=mrwskp` (also accepted as `--denoiser=tungsten-mrwskp`). Model
weights are not bundled with Tauray. A trained checkpoint must use the
`TungstenMRWSKP` architecture from the companion
`weight-sharing-kernel-prediction-denoising` checkout at commit `68cf4a5`, or
an equivalent state-dict layout.

Export a checkpoint with PyTorch available:

```powershell
python tools\export_mrwskp.py `
  C:\path\to\checkpoint.pt `
  data\mrwskp\tungsten-64spp.mrwskp
```

Then run it as a peer ReSTIR denoiser:

```powershell
build\tauray.exe scene.glb `
  --renderer=restir `
  --denoiser=mrwskp `
  --mrwskp-model=data\mrwskp\tungsten-64spp.mrwskp `
  --restir.demodulated-output=auto `
  --accumulation=off
```

## Runtime contract

- predictor channels: Tungsten-Filmic full color (3), albedo (3), encoded
  world normal (3), and per-frame normalized device depth (1);
- filtered signal: full linear HDR color divided by `albedo + 0.01`, with unit
  modulation for misses;
- architecture: five 48-channel encoder levels, five transposed-convolution
  decoder levels, and prediction heads at full, half, and quarter resolution;
- reconstruction: shared 3x3 and 5x5 kernels followed by the paper's
  coarse-to-fine low-frequency replacement;
- temporal state: none. This is the spatial 64-spp Tungsten variant.

The albedo offset can be changed with `--mrwskp.albedo-epsilon`, but it must
match the value used to prepare training irradiance and targets. The default is
`0.01`.

The `.mrwskp` file stores fixed architecture metadata followed by 287,343
little-endian float32 parameters. Tauray validates every layer shape and offset
before allocating GPU resources. Convolution and transposed-convolution weights
use one output-major `[out, in, 3, 3]` layout; the exporter converts PyTorch's
transposed-convolution tensors automatically.

Architecture references:

- [MultiResolutionKernelPredictionCNN](https://github.com/xmeng525/MultiResolutionKernelPredictionCNN)
- [Real-time Monte Carlo Denoising with Weight Sharing Kernel Prediction Network](https://doi.org/10.1111/cgf.14338)

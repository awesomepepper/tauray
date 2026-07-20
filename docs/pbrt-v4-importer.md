# Restricted PBRT v4 importer

Tauray accepts `.pbrt` and `.pbrt.gz` scene files through a native, strict
importer. PBRT scene data is parsed into a CPU-only intermediate scene and is
then converted to Tauray's existing scene components. PBRT `Sampler`,
`Integrator`, `Accelerator`, `Film`, `PixelFilter`, and `Option` directives do
not alter Tauray renderer settings; one consolidated warning is printed for
each ignored directive type.

The first version supports Include, static affine transforms and attribute
state, object instances, triangle meshes, triangular PLY/PLY.GZ meshes,
diffuse/conductor/dielectric materials, constant and imagemap textures,
point/spot/distant/diffuse-area lights, PBRT equal-area infinite lights, and
perspective cameras. Unsupported semantics such as media, animation,
displacement, alpha cutouts, coated materials, procedural textures, spectral
files, non-triangle geometry, and projective transforms are fatal and include
the original file/line/column and Include stack.

Example:

```powershell
.\build\Debug\tauray.exe --renderer=path-tracer --display=headless `
  --headless=tmp/pbrt --filetype=png --frames=1 test/pbrt/features.pbrt
```

The same input works with `--renderer=restir` and the existing Stereo ReSTIR
presets; the importer never reads PBRT integrator options to select a Tauray
algorithm.

## Official Ganesha baseline

Download the `ganesha` directory from the official
`mmp/pbrt-v4-scenes` repository, including `textures/` and `geometry/`. The
unmodified scene is expected to stop with an explicit unsupported
`coateddiffuse` diagnostic:

```powershell
.\build\Debug\tauray.exe --renderer=path-tracer --display=headless `
  --headless=tmp/ganesha-original --filetype=none `
  C:\scenes\ganesha\ganesha.pbrt
```

Create a separate supported-subset copy (the original download is untouched):

```powershell
.\tools\make-supported-ganesha.ps1 `
  -Source C:\scenes\ganesha\ganesha.pbrt `
  -Output C:\scenes\ganesha\ganesha-tauray.pbrt

.\build\Debug\tauray.exe --renderer=path-tracer --display=headless `
  --headless=tmp/ganesha --filetype=png --frames=1 `
  C:\scenes\ganesha\ganesha-tauray.pbrt
```

The conversion script changes only the unsupported coating block to a diffuse
material block and removes its coating-only roughness parameters. All geometry,
textures, lights, transforms, and camera data remain from the downloaded scene.

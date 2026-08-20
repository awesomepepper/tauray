Tauray
=======

|![Sponza and lots of teapots rendered in Tauray.](docs/images/teapot_sponza.png)                                                                          |
|----------------------------------------------------------------------------------------------------------------------------------------------------------|
| The famous "Sponza" scene with teapots. 1920x1080 image (4096 spp, 4 bounces), rendered with Tauray in 15 seconds on a dual-GPU setup with RTX 3090 and RTX 2080 Ti. |

Tauray is a real-time rendering framework, with a focus on distributed computing, scalability,
portability and low latency. It uses C++17 and Vulkan, primarily relying on the `VK_KHR_ray_tracing`
extension, but comes with a fallback rasterization mode that can be used on devices that
do not have that extension.

Tauray development is led by the [VGA research group](https://webpages.tuni.fi/vga/)
in Tampere University. The project is described in a conference publication ([DOI link](https://doi.org/10.1145/3550340.3564225)),
which includes performance benchmarks and more information on Tauray.
[A pre-print is available.](https://webpages.tuni.fi/vga/publications/Tauray2022.pdf)

Measurements in the publication are done with the [v1.0.0 release](https://github.com/vga-group/tauray/releases/tag/v1.0.0).
For practical purposes however, we recommend always using the latest available
release instead, as there are bug fixes and additional features included.

## License

Tauray is licensed under LGPL version 2.1. You can find the license text in
[COPYING.LESSER](COPYING.LESSER). External dependencies in the `external`
folder have their own licenses specified either at the start of each file or as
separate license text files.

## Features

- Real-time path tracing (`--renderer=path-tracer`)
  - Accumulation mode (`--accumulation`)
  - Denoising (`--denoiser=svgf`, `--denoiser=bmfr`, or
    `--denoiser=wskp`)
- ReSTIR DI & PT (`--renderer=restir`)
  - DI is used when (`--max-ray-depth=2`, e.g. single bounce)
  - Supports reconnection shift, random replay shift and hybrid shift
  - Native Vulkan three-resolution Tungsten MR-WSKP (`--denoiser=mrwskp`)
  - Optional NVIDIA NRD RELAX denoising (`--denoiser=nrd`)
  - Optional Intel Open Image Denoise RT denoising (`--denoiser=oidn`)
- Offline rendering (`--headless=output_file`)
  - Animations with `--animation`
  - Output file type with `--filetype=[png,exr]`
- DDISH-GI, as used in the [DDISH-GI publication](https://doi.org/10.1007/978-3-030-89029-2_34) (`--renderer=dshgi`)
  - Remote probe rendering (`--renderer=dshgi-server` and `--renderer=dshgi-client`)
  - Note that scenes for DDISH-GI need to be authored to include the probe grid:
    use the included Blender glTF export plugin and place an irradiance volume!
- Multi-GPU rendering (real-time and offline!)
  - All compatible GPUs are used by default (you can limit to one with `--devices=0`)
- Light field rendering
  - Real-time for Looking Glass displays: `--display=looking-glass`
  - Offline: `--camera-grid=w,h,x,y` and `--camera-recentering-distance=distance`
- VR rendering (`--display=openxr`)

And more, [see the user manual for details.](docs/tauray_user_manual.pdf)

## Building

Clone the repository recursively with
`git clone --recursive https://github.com/vga-group/tauray/`.

Tauray has been tested on the Ubuntu 22.04 operating system. Building on Ubuntu
22.04 can be done as follows:

1. Install dependencies: `sudo apt install build-essential cmake libsdl2-dev libglm-dev libczmq-dev libnng-dev libcbor-dev vulkan-tools libvulkan-dev vulkan-validationlayers libxcb-glx0-dev glslang-tools libassimp-dev`
2. `cmake -S . -B build`
3. `cmake --build build`
4. `build/tauray my_scene.glb`

Building with Windows is also possible but not recommended. You can use the
CMakeLists.txt with Visual Studio. A vcpkg.json is provided in this repository
to handle dependencies with Windows builds. Note that multi-GPU rendering is not
supported on Windows.

### Optional NVIDIA NRD support

The ReSTIR PT renderer can use the pinned NVIDIA NRD v4.17.3 RELAX denoiser.
NRD support requires CMake 3.30 or newer and is enabled explicitly:

```bash
cmake -S . -B build -DTAURAY_ENABLE_NRD=ON
cmake --build build --config Release
build/tauray --renderer=restir --denoiser=nrd my_scene.glb
```

`--restir.demodulated-output=auto` selects the required diffuse/specular signal
layout automatically. Run `build/tauray --help` for the `--nrd` history,
denoising-range and validation-overlay settings.

### Tungsten 64-spp multi-resolution WSKP

The independent ReSTIR and ReSTIR Hybrid renderers can run the paper's
three-resolution, five-level U-Net MR-WSKP architecture entirely in Vulkan
compute. The bundled default weights were overfit on the 60-frame kitchen
ReSTIR sequence at 1 spp against freshly rendered 16384-spp PT references.
They are intended for this kitchen experiment; use `--mrwskp-model` to select
other weights.

```bash
build/tauray --renderer=restir --denoiser=mrwskp \
  kitchen_extended.gltf
```

`--restir.demodulated-output=auto` resolves to full linear HDR output (`off`).
MR-WSKP is spatial-only, matching the 64-spp Tungsten experiment, and does not
consume or retain temporal history. See `data/mrwskp/README.md` for the exact
checkpoint contract and runtime pipeline.

### Optional Intel Open Image Denoise support

The independent ReSTIR and ReSTIR Hybrid renderers can use the
[Open Image Denoise 2.5.1](https://github.com/RenderKit/oidn/releases/tag/v2.5.1)
`RT` filter. Download the external OIDN SDK, then point CMake at its config
directory; no OIDN binaries or model weights are stored in this repository.

```bash
cmake -S . -B build/oidn -DTAURAY_ENABLE_OIDN=ON \
  -DOpenImageDenoise_DIR=/path/to/oidn/lib/cmake/OpenImageDenoise-2.5.1
cmake --build build/oidn --config Release
build/oidn/tauray --renderer=restir --denoiser=oidn my_scene.glb
```

On Windows, the complete OIDN runtime directory (including the CPU/CUDA device
plugins) is copied beside `tauray.exe`. `--oidn.device=auto` prefers same-GPU
CUDA/Vulkan zero-copy interop and warns before falling back to CPU staging;
`--oidn.device=cuda` treats unavailable interop as an error. OIDN consumes full
linear HDR beauty, so `--restir.demodulated-output=auto` resolves to `off` and
an explicit `on` is rejected.

## Usage

To launch a simple interactive path tracing session with the included test model:

```bash
build/tauray test/test.glb --preset=accumulation
```

[See the user manual for more detailed usage documentation.](docs/tauray_user_manual.pdf)

## Benchmarking with Tauray

To measure representative benchmarks with Tauray, please build a release build
and **disable validation**:

1. Delete your existing build directory (if applicable)
2. `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`
3. `cmake --build build`
4. `build/tauray --validation=off -t my_scene.glb`

You may also want to set `--force-double-sided` for better performance if your
scene does not require single-sided surfaces. Also, remember to set
`--max-ray-depth` appropriately for the type of benchmark, the default is quite
high. It sets the number of bounces.

By default, Tauray will use all GPUs with support for the required extensions.
If you wish to use a specific GPU on a multi-GPU system, use `--devices=0` (or
any other index; the first thing Tauray prints is the devices it picked.)

In the output with the `-t` flag, lines starting with `HOST: ` are total
frametimes, which you most likely want to measure. The first few frametimes of
a run can be weird as in-flight frames haven't been queued properly and some
initialization still runs, so please exclude those if possible.
`--warmup-frames` can also be used for this purpose.

[See the user manual for more detailed info on configuring Tauray for you benchmark setup.](docs/tauray_user_manual.pdf)

## Citation

If you use Tauray in a research paper, please cite our paper with the
format below:

```bibtex
@inproceedings{Ikkala22,
    author={Ikkala, Julius and Mäkitalo, Markku and Lauttia, Tuomas and Leria, Erwan and Jääskeläinen, Pekka},
    title={Tauray: A Scalable Real-Time Open-Source Path Tracer for Stereo and Light Field Displays},
    year={2022},
    booktitle={SIGGRAPH Asia 2022 Technical Communications},
    series={SA '22 Technical Communications},
    location={Daegu, Republic of Korea},
    doi={10.1145/3550340.3564225},
    address={New York, NY, USA},
    publisher={Association for Computing Machinery},
    url={https://webpages.tuni.fi/vga/publications/Tauray2022.pdf}
}
```

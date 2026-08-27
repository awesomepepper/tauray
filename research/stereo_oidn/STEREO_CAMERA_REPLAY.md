# Tracked stereo-rig replay for Stereo ReSTIR/OIDN data

The offline renderer accepts `tauray.stereo-camera-replay.v1` files through
`--stereo-camera-replay=<path>`. The purpose is to replay the *same* tracked
frame state for low-SPP Stereo ReSTIR, high-SPP references, AOVs and optional
exact-center views. It does not turn the project into a temporal frame
generator: every Stereo OIDN target is still the same-frame, same-eye
high-SPP image.

`test/stereo_camera_replay.json` is a two-frame executable example with
different per-eye projection/clip parameters and a non-horizontal baseline.

## Recording an OpenXR rig

No headset is required to *replay* or render the data, but a measured D1/D2
trajectory should originate from the headset/runtime it claims to represent.
Record a bounded OpenXR session with Tauray's existing camera logger:

```text
tauray --display=openxr --frames=300 --camera-log=trace scene.gltf
```

The primary stereo view order writes `trace0.json` (left) and `trace1.json`
(right). Camera logs now store the unjittered projection as well as the view
matrix in every frame, so runtime FOV changes are not collapsed to one final
projection. Convert the pair into the offline contract with:

```text
python tools/openxr_camera_logs_to_stereo_replay.py \
  --left trace0.json --right trace1.json \
  --rig-id headset-calibration-id --trajectory-id recording-id \
  --output headset-trace.json
```

The converter accumulates the logged frame deltas into deterministic scene
times. Use `--omit-scene-time` for a strictly static D1 trace. An optional
third `--center` log is accepted only when an explicit virtual-center camera
was actually recorded; the converter does not invent one from the eye pair.

## Contract

```json
{
  "schema": "tauray.stereo-camera-replay.v1",
  "matrix_layout": "glm_column_major_flattened",
  "clip_space": "vulkan_ndc_xy_minus1_1_z_0_1",
  "rig_id": "headset-model-or-calibration-id",
  "trajectory_id": "recording-or-synthetic-trajectory-id",
  "frames": [
    {
      "id": "stable-source-frame-id",
      "scene_time_seconds": 0.0,
      "left": {"projection": [16], "view": [16]},
      "right": {"projection": [16], "view": [16]},
      "center": {"projection": [16], "view": [16]}
    }
  ]
}
```

Matrices are flattened in GLM column-major order. `view` maps world space to
eye space. Projection matrices must be finite, invertible, axis-aligned,
right-handed Vulkan projections with NDC x/y in `[-1,1]` and depth in `[0,1]`.
Per-eye pose, IPD, vertical baseline, orientation, FOV, principal-point offset
and clip range may all vary by frame and between eyes. Skewed or reversed-Z
matrices are rejected because Tauray's existing shader camera ABI does not
describe them safely.

`scene_time_seconds` is optional for static scenes, but must be present on
every frame when used. A profile scene may set an `animation` name; the runner
then seeks that animation to the replay's absolute time for every isolated
reference/AOV job. This prevents reference frame N from accidentally depicting
scene state 0.

`center` is optional unless `request_exact_center` is enabled. It must be an
explicitly defined virtual-center view from the same rig calibration. The data
pipeline never invents it by averaging two projection matrices or poses.

## Experiment profile

Add the replay and, for dynamic glTF scenes, the animation name to a scene:

```json
{
  "name": "tracked-scene",
  "path": "{scene_root}/tracked-scene/scene.gltf",
  "stereo_camera_replay": "{repo}/data/camera-traces/headset-a.json",
  "animation": "Walk",
  "zero_disparity_distance": 3.0
}
```

`zero_disparity_distance` is optional for replay scenes and is retained only
as descriptive legacy metadata when present. It does not alter replayed
matrices.

The `capture` command renders one reference pair per measured replay frame,
plays the full sequence for Stereo ReSTIR reuse-off/on, and renders every exact
center AOV from that same source frame. Preprocessing stores targets as
`static/<scene>__fXXXXXX.npz`; reuse cells and random seeds share the matching
per-frame target without duplicating it.

## What this covers

- D0/D1: synthetic or measured static rig traces, including asymmetric eye
  projections and varying calibrated IPD.
- D2: tracked head motion and optional deterministic scene animation, with
  same-frame high-SPP targets.
- D3 is intentionally outside this renderer contract. Lens distortion,
  compositor timewarp/spacewarp, display persistence and optics require a
  separate system-level evaluation capture; they should not be baked into the
  linear-HDR denoiser target.

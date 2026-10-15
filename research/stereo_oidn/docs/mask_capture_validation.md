# MASK coverage repair and capture admission

## Scope

This change is based on `b63ba35` on `codex/residual-experts-oidn`. It fixes
glTF MASK surface coverage, not the neural network or the server-only paired
PT/AOV capture implementation. `paired_capture.py` and
`pt_single_capture_gpu_regression.py` are not present in this checkout.

The importer preserves MASK and its cutoff (default 0.5). Effective coverage
is one iff `baseColorFactor.a * textureAlpha >= alphaCutoff`; otherwise zero.
Equal-to-cutoff, cutoff zero, cutoff one, and cutoff greater than one are all
intentional cases. MASK geometry conservatively reaches alpha testing even
with a constant alpha of one. Non-MASK behavior, including the existing
OPAQUE/BLEND handling and transmission, remains unchanged. This is **not a
complete glTF alpha-mode conformance fix**.

The GPU material layout stays 80 bytes: metallic/roughness occupy `.xy`,
the previously unused `.z` stores cutoff, and flags bit 2 marks MASK. All
read/write sites were checked; CPU size and offsets have static assertions.

The shared coverage rule is used by normal/feature any-hit, current/previous
ray queries and their visibility tests, any-hit shadows, forward G-buffer
rasterization, and shadow maps. Raster fragments failing MASK are discarded
before depth/G-buffer writes; passing fragments feed alpha-to-coverage a full
coverage value. The depth prepass skips potentially transparent geometry.

Explicit triangle-light sampling also needs endpoint coverage: its shadow
ray stops before the sampled emitter and therefore cannot reject a hole in
that emitter. PT, ReSTIR and legacy consumers now apply MASK at that endpoint.
This extra defect was exposed while developing an emissive test fixture.
The endpoint alpha test uses full-precision mesh UVs and base LOD to match
ray traversal, without changing the existing emission texture filter or the
non-MASK sampling estimator.

## Tests and commands

### Rig branch integration

The renderer repair is also integrated into `codex/stereo-oidn-rig-replay-data`
from residual-experts commit `4cb5d61`. Rig does not have the single-camera
branch's `--restir.capture-oidn` option: its regression script uses the existing
ReSTIR capture interface and therefore exports **effective WSKP albedo**.
The synthetic guide fixtures keep all checked RGB components above the
demodulation epsilon, where effective and source albedo agree. Real-scene
guide repeatability here does not certify true-reflectance OIDN input semantics
or replace stereo/paired dataset admission. Renderer/shader changes are the
same repair; no residual-experts network or single-camera capture features
are imported into Rig.

After rebuilding, run CTest and the Python suite as usual. Set `PYTHONPATH`
to this checkout's `research/stereo_oidn` when borrowing another worktree's
Python environment; do not accidentally import the sibling's package.
The new CPU test
`material_mask_cpu_test` checks defaults and opaque fast-path classification.
The opt-in GPU suite requires NumPy, OpenEXR and a ray-tracing GPU. Validation
and synchronization validation are enabled by default. `--no-validation`
is available only for machines without layers and must be reported as such.
Each output directory must be new; no test deletes prior results.

```bash
python test/material_mask_gpu_regression.py /path/to/tauray /new/output/mask
python test/pt_seed_gpu_regression.py /path/to/tauray /new/output/seeds
python test/pt_restir_compat_smoke.py /path/to/tauray /new/output/compat --legacy-stereo
python test/pt_restir_gpu_regression.py /path/to/tauray /new/output/pt-restir
```

Omit `--legacy-stereo` if those optional renderers were not built. The MASK
suite checks deterministic front/back selection (not only repeatability),
constant and textured alpha including factor multiplication, multiple seeds,
custom shadow cutoff, raster depth behavior, true ReSTIR albedo/normal AOVs,
and cutout emissive endpoints. Its emission-only first-hit fixtures deliberately
have a black BSDF and IOR=1: their beauty is deterministic. Ordinary PT beauty
must remain seed-dependent, which is checked separately by the seed suite.
Section selectors `primary`, `texture`, `legacy`, `shadow`, `guides`, and
`emitter` are available for diagnosis; default `all` runs them all.

For the real bathroom scene:

```bash
python test/material_mask_gpu_regression.py /path/to/tauray /new/output/bathroom-320 \
  --section scene --scene /path/to/bathroom_extended.gltf
python test/material_mask_gpu_regression.py /path/to/tauray /new/output/bathroom-720 \
  --section scene --scene /path/to/bathroom_extended.gltf --width 1280 --height 720
```

These scene checks use seeds 330001 and 330002, point film, a single camera,
no TAA jitter, and 1 spp non-accumulated PT. They verify the existing feature
renderer's guides and synchronous ReSTIR guides across seeds, while checking
that PT beauty still varies. **They do not substitute for the server's
same-pass PT/AOV test and do not independently reproduce its three-pixel
statistics.** Per-command logs and numerical summaries are preserved.

## Server handoff / limitations

Preserve and reconcile the server's uncommitted capture work before integrating
this commit. Its `task-only.patch` is relative to its pre-task working tree,
not necessarily this checkout. Rebuild with the final combined source, and
rerun the server's synthetic MASK and bathroom same-pass PT/AOV tests, then
all-scene admission. Do not weaken `clean_aux` validation or freeze an arbitrary
guide seed to hide noise. BLEND does not gain a clean-guide guarantee here.

Use new capture directories and rebuild references after integration. A MASK
repair changes visibility, shadows and sometimes illumination; old high-SPP
references are not interchangeable with the corrected result. Do not silently
reuse them by bypassing fingerprints.

Texture LOD/filtering and subpixel/DOF sampling can still differ between raster
and ray paths. The constant-texture tests isolate alpha semantics; they do not
prove general pixelwise PT/raster equality or clean auxiliaries for every
scene. Dynamic materials, animated cutouts, transparent coverage and temporal
denoising are not certified by these static tests.

## Local verification record (original residual-experts branch)

Release build and 11/11 CTest tests passed on Windows / RTX 4070 Ti.
The Python regression suite passed 523 tests, with the opt-in real capture
test skipped in that invocation. A separate invocation enabled it and passed
all 10 tests in `test_single_capture.py` (including real capture, preprocessing,
authenticated resume and legacy WSKP control).

Final acceptance on the corrected source:

- All 81 render jobs in the MASK GPU suite passed, with validation and sync
  validation enabled. Outputs: `result/mask-acceptance/semantics`.
- Both Sobol seed suites passed: `result/mask-acceptance/seeds`.
- All compatibility checks including legacy spatial0/spatial2 passed:
  `result/mask-acceptance/compat`.
- The full existing PT/ReSTIR GPU regression passed (light splitting,
  environment lighting, delta directional lights, accumulation, camera motion,
  PT/ReSTIR/stereo/raster-hybrid/SVGF synchronization):
  `result/mask-acceptance/pt-restir`.
- Bathroom 320x180 (`result/mask-bathroom-320`) and 1280x720
  (`result/mask-acceptance/bathroom-720`) passed. Feature-renderer albedo/normal
  and synchronous ReSTIR albedo/normal each had zero changed pixels between
  seeds 330001 and 330002. PT beauty changed at 21,068 and 339,731 pixels,
  respectively; path noise was not frozen to make guides look stable.

The GPU reports above are local functionality/regression evidence, not a
server paired-dataset admission certificate or a denoising-quality result.

## Rig integration verification (2026-09-14)

The renderer repair was cherry-picked as `c234cec` on top of `89c2127`.
All 15 changed renderer source/shader files match `4cb5d61`. The absent
residual-experts-only data guide was not imported. A follow-up adjusts only
the GPU regression's capture command and this documentation for Rig.

- Release build passed; CTest 11/11 passed, including MASK classification,
  stereo camera replay, capture CPU/structure and stereo isolation tests.
- Python capture contract/cache tests: 14/14 passed.
- MASK GPU suite: 81/81 render jobs passed with validation and synchronization
  validation enabled, using Rig's existing effective-albedo capture interface.
- PT/ReSTIR `--skip-lights` suite: 11/11 jobs passed (accumulation, camera
  movement/reset, and five validation-enabled synchronization jobs, including
  `stereo-restir-v2.1`). This was not another full light-splitting regression.

Local GPU artifacts are in `C:/code/mask-rig-integration-20260914/semantics`
and `C:/code/mask-rig-integration-20260914/sync-accum`. The tested executable
was built at `c234cec`; subsequent test/documentation edits do not change its
renderer sources. Reconfigure and rebuild after syncing the final branch to
record its final commit in newly captured datasets. The existing untracked
tools remain untouched; server code/data were not changed by this integration.

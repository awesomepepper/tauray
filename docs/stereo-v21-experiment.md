# Stereo ReSTIR v2.1 binocular-consistency experiment

The experiment runner compares three paired configurations:

- **A**: `independent-restir`
- **B**: `stereo-restir-v2.1-reuse-off`
- **C**: `stereo-restir-v2.1-reuse-on`

`C/A` is the external comparison and `C/B` isolates the effect of cross-eye
fusion. The primary score is reference-corrected, geometry-warped binocular
consistency error (BCE). The report also contains NBI, inter-eye error
correlation, linear-HDR confirmation, per-eye error, spatial error, temporal
flicker, depth/material subgroups, and v2.1 mechanism masks.

## Build

Build both the renderer and streaming analysis executable:

```powershell
cmake --build build --config Debug --target tauray stereo-v21-metrics
```

Use `Release` for the formal experiment.

## Run

The smoke profile is deliberately small and does not apply scientific effect
gates. Its split references use 512 spp to keep the end-to-end check short;
the formal and HD profiles use the required 16K spp per split (effective 32K
after averaging):

```powershell
py -3 tools/run_stereo_v21_experiment.py all --profile smoke
```

Run the 640x360, five-scene, 32-seed experiment with:

```powershell
py -3 tools/run_stereo_v21_experiment.py all --profile formal `
  --scene-root C:\code\scene
```

The 1280x720 sensitivity profile is `formal_hd`. Long experiments are
resumable: completed render, reference, AOV, geometry, and analysis artifacts
are validated and skipped. The phases can also be invoked separately with
`prepare`, `run`, `analyze`, and `report`.

By default, RAW sequences are removed after a passing report and retained after
a failure only for scene/seed pairs that violate an effect or quality
threshold. Use `--keep-raw=all` or `--keep-raw=none` to override that behavior.
Exit code 0 means pass, 2 means the reference floor is insufficient, and 3
means a formal acceptance gate failed.

Outputs are written below `result/stereo-v21/<profile>/`:

- `manifest.json`: binary/configuration fingerprints and every executed command;
- `pairs.csv`: one row per scene, seed, and analysis region;
- `summary.json`: bootstrap intervals, permutation tests, gates, and decision;
- `report.md`: human-readable result;
- `plots/forest.svg`: primary paired effect sizes and confidence intervals.

The formal profile references external scenes through `{scene_root}`. Copy and
edit the JSON profile, or pass a profile JSON path, to change the scene set
without modifying the runner.

## Diagnostic renderers

`--renderer=material` writes metallic, roughness, transmittance, and output IOR
to RGBA. `--renderer=surface-key` writes the low/high 16-bit words of the exact
flattened instance and primitive IDs to RGBA, so float RAW output preserves all
32 bits.

`--stereo-restir-v21.status-output=<directory>` writes
`status_left_000000.u32` and `status_right_000000.u32` files. Each contains one
native-endian uint32 per pixel with the same status flags used by the v2.1
correspondence/fusion shaders, including the rejection code in bits 8 and
above. The analyzer reconciles every flag and rejection count with stats v1.
This option is intended for offline diagnostics, can be used without stats,
and is disabled by default.

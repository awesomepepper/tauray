#!/usr/bin/env python3
"""Black-box correctness gates for Tauray's strict E/pi renderer."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pyexr


def read_rgb(path: Path) -> np.ndarray:
    image = np.asarray(pyexr.read(str(path)), dtype=np.float32)
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError(f"Expected RGB EXR at {path}, got {image.shape}")
    return image[:, :, :3]


def render(
    executable: Path,
    root: Path,
    scene: Path,
    renderer: str,
    spp: int,
    seed: int,
    output: Path,
) -> np.ndarray:
    prefix = output / renderer
    prefix.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(executable),
        f"--renderer={renderer}",
        f"--samples-per-pixel={spp}",
        f"--samples-per-pass={min(spp, 128)}",
        "--accumulation=off",
        "--sampler=uniform-random",
        "--multiple-importance-sampling=power",
        "--max-ray-depth=8",
        "--indirect-clamping=0",
        "--tonemap=linear",
        "--filetype=exr",
        "--format=rgb32",
        "--compression=zip",
        "--frames=1",
        "--width=64",
        "--height=64",
        f"--rng-seed={seed}",
        "--force-double-sided=on",
        f"--headless={prefix}",
        str(scene),
    ]
    subprocess.run(command, cwd=root, check=True)
    return read_rgb(Path(f"{prefix}0.exr"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tauray-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--executable", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("tmp/strict-irradiance-validation"))
    parser.add_argument("--statistical-seeds", type=int, default=16)
    args = parser.parse_args()
    root = args.tauray_root.resolve()
    executable = (args.executable or root / "build/Release/tauray.exe").resolve()
    output = (root / args.output).resolve() if not args.output.is_absolute() else args.output.resolve()
    scenes = root / "test/pbrt"

    material_images = {}
    material_masks = {}
    for material in ("diffuse", "metal", "glass"):
        scene = scenes / f"strict_irradiance_{material}.pbrt"
        material_images[material] = render(
            executable, root, scene, "strict-irradiance", 64, 1701, output / material
        )
        normal = render(executable, root, scene, "world-normal", 1, 1701, output / material)
        material_masks[material] = np.linalg.norm(normal, axis=2) > 0.5

    common_mask = np.logical_and.reduce(list(material_masks.values()))
    diffuse_mean = np.mean(material_images["diffuse"][common_mask], axis=0)
    environment_relative_error = float(
        np.mean(np.abs(diffuse_mean - 1.0))
    )
    invariance_relative_l1 = {}
    denominator = max(float(np.mean(np.abs(material_images["diffuse"][common_mask]))), 1e-8)
    for material in ("metal", "glass"):
        invariance_relative_l1[material] = float(
            np.mean(
                np.abs(
                    material_images[material][common_mask]
                    - material_images["diffuse"][common_mask]
                )
            )
            / denominator
        )

    emissive_scene = scenes / "strict_irradiance_emissive.pbrt"
    emissive = render(executable, root, emissive_scene, "strict-irradiance", 64, 1901, output / "emissive")
    emissive_normal = render(executable, root, emissive_scene, "world-normal", 1, 1901, output / "emissive")
    emissive_mask = np.linalg.norm(emissive_normal, axis=2) > 0.5
    emission_exclusion_max = float(np.max(np.abs(emissive[emissive_mask])))
    background_zero_max = float(np.max(np.abs(emissive[~emissive_mask])))

    area_scene = scenes / "strict_irradiance_area.pbrt"
    gt = render(executable, root, area_scene, "strict-irradiance", 4096, 900001, output / "area_gt")
    samples = [
        render(executable, root, area_scene, "strict-irradiance", 1, 3000 + seed, output / f"area_seed_{seed:02d}")
        for seed in range(args.statistical_seeds)
    ]
    area_normal = render(executable, root, area_scene, "world-normal", 1, 3000, output / "area_normal")
    area_mask = np.linalg.norm(area_normal, axis=2) > 0.5
    sample_mean = np.mean(samples, axis=0)
    gt_scale = max(float(np.mean(np.abs(gt[area_mask]))), 1e-8)
    multiseed_relative_l1 = float(np.mean(np.abs(sample_mean[area_mask] - gt[area_mask])) / gt_scale)

    report = {
        "environment_mean_rgb": diffuse_mean.tolist(),
        "environment_relative_error": environment_relative_error,
        "material_invariance_relative_l1": invariance_relative_l1,
        "emission_exclusion_max": emission_exclusion_max,
        "background_zero_max": background_zero_max,
        "multiseed_relative_l1": multiseed_relative_l1,
    }
    report["passed"] = (
        environment_relative_error < 0.02
        and max(invariance_relative_l1.values()) < 1e-5
        and emission_exclusion_max < 1e-6
        and background_zero_max < 1e-6
        and multiseed_relative_l1 < 0.15
    )
    output.mkdir(parents=True, exist_ok=True)
    with (output / "report.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

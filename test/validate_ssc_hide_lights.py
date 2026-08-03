"""Verify that SSC primary rays honor Tauray's hide-lights ray mask."""

import argparse
import math
import pathlib
import subprocess
import sys
import tempfile

import ssc_benchmark
import validate_ssc


def render(executable, scene, directory, hide_lights):
    prefix = pathlib.Path(directory) / "frame"
    command = [
        str(executable),
        str(scene),
        str(prefix),
        "1" if hide_lights else "0",
    ]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        check=False,
    )
    log = result.stdout + "\n" + result.stderr
    if result.returncode != 0:
        raise RuntimeError(
            "Tauray returned {}\ncommand: {}\n{}".format(
                result.returncode, " ".join(command), log
            )
        )
    if validate_ssc.VALIDATION_ERROR.search(log):
        raise RuntimeError(
            "Vulkan validation reported an error\ncommand: {}\n{}".format(
                " ".join(command), log
            )
        )
    outputs = ssc_benchmark.find_outputs(prefix)
    if len(outputs) != 4:
        raise RuntimeError(
            "expected 4 EXRs, found {}: {}".format(
                len(outputs), ", ".join(map(str, outputs))
            )
        )
    return ssc_benchmark.read_linear_rgb_exr(outputs[-1])


def image_energy(image):
    return math.fsum(
        value
        for channel in ("R", "G", "B")
        for value in image[channel]
    )


def image_mse(first, second):
    squared_error = []
    for channel in ("R", "G", "B"):
        squared_error.extend(
            (a - b) * (a - b)
            for a, b in zip(first[channel], second[channel])
        )
    return math.fsum(squared_error) / len(squared_error)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", required=True, type=pathlib.Path)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(
        prefix="tauray-ssc-hide-lights-"
    ) as directory:
        root = pathlib.Path(directory)
        scene = validate_ssc.write_point_light_scene(root)
        off_dir = root / "off"
        on_dir = root / "on"
        off_dir.mkdir()
        on_dir.mkdir()
        visible = render(args.executable, scene, off_dir, False)
        hidden = render(args.executable, scene, on_dir, True)

        visible_energy = image_energy(visible)
        hidden_energy = image_energy(hidden)
        difference = image_mse(visible, hidden)
        if (
            not math.isfinite(visible_energy)
            or not math.isfinite(hidden_energy)
            or visible_energy <= 1e-3
            or hidden_energy <= 1e-3
        ):
            raise RuntimeError(
                "hide-lights fixture did not expose its emissive rear "
                "surface: off={}, on={}".format(
                    visible_energy, hidden_energy
                )
            )
        if not math.isfinite(difference) or difference <= 1e-4:
            raise RuntimeError(
                "hide-lights did not change primary point-light visibility; "
                "linear RGB MSE={}".format(difference)
            )
        print(
            "SSC hide-lights ray-mask test passed: off_energy={}, "
            "on_energy={}, mse={}".format(
                visible_energy, hidden_energy, difference
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Validate SSC history invalidation across live scene mutations."""

import argparse
import pathlib
import re
import subprocess
import sys
import tempfile

from validate_ssc import (
    VALIDATION_ERROR,
    check_exr,
    check_gpu_invariants,
    parse_stats,
)


WIDTH = 65
HEIGHT = 67
TOTAL_FRAMES = 24
EVENT = re.compile(
    r"SSC_MUTATION_EVENT "
    r"kind=(material|light|environment|topology|remove-instance)"
    r"\s+expected_frame=(\d+)"
)
ZERO_COUNTERS = (
    "nonfinite_radiance",
    "worklist_overflow",
    "invalid_masks",
    "invalid_first_hits",
    "resolve_reference_mismatch",
)


def require_single_record(records, frame, label):
    matches = [
        record
        for record in records
        if record.get("gpu_ready") == 1
        and record.get("view") == 0
        and record.get("frame") == frame
    ]
    if len(matches) != 1:
        raise RuntimeError(
            "{} frame {} expected exactly one completed GPU statistics "
            "record, found {}".format(label, frame, len(matches))
        )
    return matches[0]


def validate_mutation(executable, scene, envmap, timeout):
    with tempfile.TemporaryDirectory(
        prefix="tauray-ssc-mutation-"
    ) as tmpdir:
        output_prefix = pathlib.Path(tmpdir) / "frame"
        command = [
            str(executable),
            str(scene),
            str(output_prefix),
            str(envmap),
        ]
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                "SSC mutation test timed out after {} seconds\ncommand: {}"
                .format(timeout, " ".join(command))
            ) from error

        output = result.stdout + "\n" + result.stderr
        if result.returncode != 0:
            raise RuntimeError(
                "SSC mutation executable returned {}\ncommand: {}\n"
                "stdout:\n{}\nstderr:\n{}".format(
                    result.returncode,
                    " ".join(command),
                    result.stdout,
                    result.stderr,
                )
            )
        if VALIDATION_ERROR.search(output):
            raise RuntimeError(
                "Vulkan validation reported an error during live scene "
                "mutation:\n" + output
            )
        if "SSC_MUTATION_TEST_PASS" not in output:
            raise RuntimeError(
                "SSC mutation executable did not emit its completion marker"
            )

        events = {
            kind: int(frame)
            for kind, frame in EVENT.findall(output)
        }
        if set(events) != {
            "material",
            "light",
            "environment",
            "topology",
            "remove-instance",
        }:
            raise RuntimeError(
                "missing or malformed SSC mutation event markers: {}"
                .format(events)
            )
        if not (
            events["material"]
            < events["light"]
            < events["environment"]
            < events["topology"]
            < events["remove-instance"]
        ):
            raise RuntimeError(
                "mutation events are not in "
                "material/light/environment/topology/removal order"
            )

        material_marker = output.find(
            "SSC_MUTATION_EVENT kind=material"
        )
        light_marker = output.find(
            "SSC_MUTATION_EVENT kind=light"
        )
        environment_marker = output.find(
            "SSC_MUTATION_EVENT kind=environment"
        )
        removal_marker = output.find(
            "SSC_MUTATION_EVENT kind=remove-instance"
        )
        topology_marker = output.find(
            "SSC_MUTATION_EVENT kind=topology"
        )
        material_section = output[material_marker:light_marker]
        light_section = output[light_marker:environment_marker]
        environment_section = output[
            environment_marker:topology_marker
        ]
        topology_section = output[topology_marker:removal_marker]
        removal_section = output[removal_marker:]
        radiance_message = (
            "SSC_INVALIDATE reason=shading mode=radiance-only"
        )
        hard_message = (
            "SSC_INVALIDATE reason=geometry mode=hard"
        )
        for label, section in (
            ("roughness", material_section),
            ("light", light_section),
            ("environment", environment_section),
        ):
            if section.count(radiance_message) != 1:
                raise RuntimeError(
                    "{} mutation did not produce exactly one radiance-only "
                    "SSC invalidation".format(label)
                )
            if "mode=hard" in section:
                raise RuntimeError(
                    "{} mutation unexpectedly hard-reset SSC history".format(
                        label
                    )
                )
        if topology_section.count(hard_message) != 1:
            raise RuntimeError(
                "mesh topology/ID mutation did not produce exactly one "
                "geometry hard reset"
            )
        if removal_section.count(hard_message) != 1:
            raise RuntimeError(
                "instance removal did not produce exactly one geometry hard "
                "reset"
            )

        stats = parse_stats(output)
        check_gpu_invariants(
            stats,
            strict=True,
            frames=TOTAL_FRAMES,
            adaptive=True,
            width=WIDTH,
            height=HEIGHT,
            shading_rate=0.70,
        )
        material = require_single_record(
            stats, events["material"], "material mutation"
        )
        light = require_single_record(
            stats, events["light"], "light mutation"
        )
        environment = require_single_record(
            stats, events["environment"], "environment mutation"
        )
        topology = require_single_record(
            stats, events["topology"], "topology mutation"
        )
        removal = require_single_record(
            stats, events["remove-instance"], "instance removal"
        )

        for label, record in (
            ("roughness", material),
            ("light", light),
            ("environment", environment),
        ):
            if record.get("history_valid") != 1:
                raise RuntimeError(
                    "{} mutation discarded first-hit/history state: "
                    "history_valid={}".format(
                        label, record.get("history_valid")
                    )
                )
            if record.get("reprojected", 0) <= 0:
                raise RuntimeError(
                    "{} mutation retained no reprojected stable samples"
                    .format(label)
                )
            if record.get("occupied_samples", 0) <= 0:
                raise RuntimeError(
                    "{} mutation produced an empty stable-sample cache"
                    .format(label)
                )

        for label, record in (
            ("topology mutation", topology),
            ("instance removal", removal),
        ):
            if record.get("history_valid") != 0:
                raise RuntimeError(
                    "{} did not hard-reset incompatible history".format(
                        label
                    )
                )
            if (
                record.get("reprojection_attempts", 0) != 0
                or record.get("reprojected", 0) != 0
            ):
                raise RuntimeError(
                    "{} reused samples from incompatible geometry".format(
                        label
                    )
                )

        post_mutation = [
            record
            for record in stats
            if record.get("gpu_ready") == 1
            and record.get("frame", -1) >= events["material"]
        ]
        for record in post_mutation:
            bad = {
                key: record.get(key)
                for key in ZERO_COUNTERS
                if record.get(key, 0) != 0
            }
            if bad:
                raise RuntimeError(
                    "SSC invariant failed after runtime mutation at frame "
                    "{}: {}".format(record.get("frame"), bad)
                )

        outputs = sorted(
            output_prefix.parent.glob(output_prefix.name + "*.exr")
        )
        if len(outputs) != TOTAL_FRAMES:
            raise RuntimeError(
                "expected {} mutation EXRs, found {}: {}".format(
                    TOTAL_FRAMES,
                    len(outputs),
                    ", ".join(map(str, outputs)),
                )
            )
        for path in outputs:
            check_exr(path, WIDTH, HEIGHT)

        print(
            "SSC runtime mutation regression passed: material/light/"
            "environment frames {}/{}/{} retained reprojected samples; "
            "topology frame {} and "
            "removal frame {} hard-reset history; {} finite EXRs checked."
            .format(
                events["material"],
                events["light"],
                events["environment"],
                events["topology"],
                events["remove-instance"],
                len(outputs),
            )
        )


def main():
    parser = argparse.ArgumentParser(
        description="Run SSC's in-process runtime scene-mutation regression."
    )
    parser.add_argument(
        "--executable", required=True, type=pathlib.Path
    )
    parser.add_argument("--scene", required=True, type=pathlib.Path)
    parser.add_argument("--envmap", required=True, type=pathlib.Path)
    parser.add_argument("--timeout", type=float, default=360.0)
    args = parser.parse_args()

    try:
        validate_mutation(
            args.executable, args.scene, args.envmap, args.timeout
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(
            "SSC runtime mutation validation failed: " + str(error),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

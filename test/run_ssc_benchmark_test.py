"""Run the long SSC acceptance benchmark in an isolated output directory."""

import argparse
import pathlib
import sys
import tempfile

import ssc_benchmark


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", required=True, type=pathlib.Path)
    parser.add_argument("--scene", required=True, type=pathlib.Path)
    parser.add_argument(
        "--working-directory",
        required=True,
        type=pathlib.Path,
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(
        prefix="tauray-ssc-benchmark-"
    ) as directory:
        return ssc_benchmark.main(
            [
                "--tauray=" + str(args.executable),
                "--scene=" + str(args.scene),
                "--output-dir=" + directory,
                "--working-directory=" + str(args.working_directory),
                "--width=64",
                "--height=64",
                "--frames=500",
                "--warmup=16",
                "--reference-spp=64",
                "--max-ray-depth=2",
                "--shading-rate=0.70",
            ]
        )


if __name__ == "__main__":
    sys.exit(main())

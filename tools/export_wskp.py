#!/usr/bin/env python3
"""Export a WSKP PyTorch checkpoint to Tauray's compact Vulkan format.

The exporter intentionally uses only the Python standard library. It reads the
zip-based checkpoint format written by PyTorch, extracts the model tensors, and
performs the RepVGG structural re-parameterization used by ``net.py``. Only run
it on checkpoints from a trusted source: pickle metadata is parsed, even though
global object construction is restricted to the few objects needed by these
checkpoints.
"""

from __future__ import annotations

import argparse
import collections
import io
import math
import pickle
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path


MAGIC = b"TRWSKP\0\0"
VERSION = 2
SIGNAL_CONTRACTS = {
    "legacy-bmfr": 0,
    "strict-irradiance": 1,
}


class _FloatStorage:
    pass


@dataclass(frozen=True)
class _StorageRef:
    key: str
    count: int


@dataclass(frozen=True)
class _TensorRef:
    storage: _StorageRef
    offset: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]


def _rebuild_tensor_v2(
    storage: _StorageRef,
    offset: int,
    shape: tuple[int, ...],
    stride: tuple[int, ...],
    _requires_grad: bool,
    _backward_hooks: object,
) -> _TensorRef:
    return _TensorRef(storage, offset, tuple(shape), tuple(stride))


class _CheckpointUnpickler(pickle.Unpickler):
    """Minimal unpickler for tensor metadata in the supplied checkpoints."""

    def find_class(self, module: str, name: str) -> object:
        allowed = {
            ("collections", "OrderedDict"): collections.OrderedDict,
            ("torch", "FloatStorage"): _FloatStorage,
            ("torch._utils", "_rebuild_tensor_v2"): _rebuild_tensor_v2,
        }
        try:
            return allowed[(module, name)]
        except KeyError as exc:
            raise pickle.UnpicklingError(
                f"unsupported checkpoint global: {module}.{name}"
            ) from exc

    def persistent_load(self, saved_id: object) -> _StorageRef:
        if not isinstance(saved_id, tuple) or len(saved_id) < 5:
            raise pickle.UnpicklingError(
                "invalid persistent storage reference"
            )
        kind, storage_type, key, _location, count = saved_id[:5]
        if kind != "storage" or storage_type is not _FloatStorage:
            raise pickle.UnpicklingError(
                "only float tensor storages are supported"
            )
        return _StorageRef(str(key), int(count))


class _Checkpoint:
    def __init__(self, path: Path):
        self.archive = zipfile.ZipFile(path)
        names = self.archive.namelist()
        data_pickle = next(
            (name for name in names if name.endswith("/data.pkl")),
            None,
        )
        if data_pickle is None:
            raise ValueError(
                f"{path} is not a supported zip-based PyTorch checkpoint"
            )
        self.prefix = data_pickle[: -len("data.pkl")]
        metadata = self.archive.read(data_pickle)
        root = _CheckpointUnpickler(io.BytesIO(metadata)).load()
        if not isinstance(root, dict) or "model_state_dict" not in root:
            raise ValueError("checkpoint does not contain model_state_dict")
        self.signal_contract = root.get("signal_contract", "legacy-bmfr")
        self.state = root["model_state_dict"]

    def close(self) -> None:
        self.archive.close()

    def tensor(self, name: str) -> tuple[tuple[int, ...], list[float]]:
        try:
            ref = self.state[name]
        except KeyError as exc:
            raise ValueError(f"checkpoint is missing {name}") from exc
        if not isinstance(ref, _TensorRef):
            raise ValueError(f"{name} is not a supported tensor")

        expected_stride = []
        running = 1
        for size in reversed(ref.shape):
            expected_stride.append(running)
            running *= size
        if ref.stride != tuple(reversed(expected_stride)):
            raise ValueError(
                f"{name} is non-contiguous and cannot be exported"
            )

        raw = self.archive.read(f"{self.prefix}data/{ref.storage.key}")
        if len(raw) != ref.storage.count * 4:
            raise ValueError(f"invalid storage size for {name}")
        storage = struct.unpack(f"<{ref.storage.count}f", raw)
        count = math.prod(ref.shape)
        values = list(storage[ref.offset : ref.offset + count])
        if len(values) != count:
            raise ValueError(f"tensor {name} exceeds its backing storage")
        return ref.shape, values


def _fuse_layer(
    checkpoint: _Checkpoint,
    stem: str,
    add_identity: bool,
) -> tuple[int, int, list[float]]:
    shape5, weight5 = checkpoint.tensor(f"{stem}_5.weight")
    shape3, weight3 = checkpoint.tensor(f"{stem}_3.weight")
    shape1, weight1 = checkpoint.tensor(f"{stem}_1.weight")
    if len(shape5) != 4 or shape5[2:] != (5, 5):
        raise ValueError(f"unexpected {stem} 5x5 tensor shape: {shape5}")
    output_channels, input_channels = shape5[:2]
    if shape3 != (output_channels, input_channels, 3, 3):
        raise ValueError(f"unexpected {stem} 3x3 tensor shape: {shape3}")
    if shape1 != (output_channels, input_channels, 1, 1):
        raise ValueError(f"unexpected {stem} 1x1 tensor shape: {shape1}")
    if add_identity and input_channels != output_channels:
        raise ValueError(
            f"identity branch for {stem} requires equal channel counts"
        )

    fused = list(weight5)
    for output_channel in range(output_channels):
        for input_channel in range(input_channels):
            dst_base = (
                output_channel * input_channels + input_channel
            ) * 25
            src3_base = (
                output_channel * input_channels + input_channel
            ) * 9
            for y in range(3):
                for x in range(3):
                    fused[dst_base + (y + 1) * 5 + x + 1] += weight3[
                        src3_base + y * 3 + x
                    ]
            fused[dst_base + 12] += weight1[
                output_channel * input_channels + input_channel
            ]
            if add_identity and output_channel == input_channel:
                fused[dst_base + 12] += 1.0
    return input_channels, output_channels, fused


def export_checkpoint(
    input_path: Path,
    output_path: Path,
    signal_contract_override: str | None = None,
) -> None:
    checkpoint = _Checkpoint(input_path)
    try:
        signal_contract = signal_contract_override or checkpoint.signal_contract
        if signal_contract not in SIGNAL_CONTRACTS:
            raise ValueError(
                f"unsupported signal contract {signal_contract!r}; "
                f"expected one of {tuple(SIGNAL_CONTRACTS)}"
            )
        layers = [
            _fuse_layer(checkpoint, "conv1", False),
            _fuse_layer(checkpoint, "conv2", True),
            _fuse_layer(checkpoint, "conv3", True),
            _fuse_layer(checkpoint, "conv4", True),
            _fuse_layer(checkpoint, "conv5", True),
            _fuse_layer(checkpoint, "conv_final", False),
        ]
    finally:
        checkpoint.close()

    expected_shapes = [(10, 14)] + [(14, 14)] * 4 + [(14, 12)]
    actual_shapes = [
        (input_count, output_count)
        for input_count, output_count, _ in layers
    ]
    if actual_shapes != expected_shapes:
        raise ValueError(
            f"checkpoint architecture {actual_shapes} does not match "
            f"WSKP {expected_shapes}"
        )

    descriptions = []
    flat_weights: list[float] = []
    for input_count, output_count, weights in layers:
        descriptions.append(
            (input_count, output_count, 5, len(flat_weights))
        )
        flat_weights.extend(weights)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as output:
        output.write(
            struct.pack(
                "<8sIII",
                MAGIC,
                VERSION,
                len(layers),
                SIGNAL_CONTRACTS[signal_contract],
            )
        )
        for description in descriptions:
            output.write(struct.pack("<IIII", *description))
        output.write(
            struct.pack(f"<{len(flat_weights)}f", *flat_weights)
        )

    print(
        f"Exported {input_path} -> {output_path} "
        f"({len(flat_weights)} fused weights, contract={signal_contract})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint",
        type=Path,
        help="input model.pt checkpoint",
    )
    parser.add_argument(
        "output",
        type=Path,
        help="output .wskp file",
    )
    parser.add_argument(
        "--signal-contract",
        choices=tuple(SIGNAL_CONTRACTS),
        default=None,
        help="Override checkpoint metadata (primarily for legacy checkpoints)",
    )
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.output, args.signal_contract)


if __name__ == "__main__":
    main()

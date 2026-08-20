#!/usr/bin/env python3
"""Export TungstenMRWSKP PyTorch weights to Tauray's compact binary format."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Any

import torch


MAGIC = b"TRMRWSKP"
VERSION = 1
PREDICTOR_CHANNELS = 10
FEATURE_CHANNELS = 48
KERNEL_COUNT = 2
CONTRACT_FULL_BEAUTY_ALBEDO = 0

CONVOLUTION = 0
TRANSPOSED_CONVOLUTION = 1


@dataclass(frozen=True)
class LayerSpec:
    name: str
    kind: int
    input_channels: int
    output_channels: int


LAYERS = (
    LayerSpec("importance_net.encoder.0.0", CONVOLUTION, 10, 48),
    LayerSpec("importance_net.encoder.1.0", CONVOLUTION, 48, 48),
    LayerSpec("importance_net.encoder.2.0", CONVOLUTION, 48, 48),
    LayerSpec("importance_net.encoder.3.0", CONVOLUTION, 48, 48),
    LayerSpec("importance_net.encoder.4.0", CONVOLUTION, 48, 48),
    LayerSpec("importance_net.decoder.0", TRANSPOSED_CONVOLUTION, 48, 48),
    LayerSpec("importance_net.decoder.1", TRANSPOSED_CONVOLUTION, 96, 48),
    LayerSpec("importance_net.decoder.2", TRANSPOSED_CONVOLUTION, 96, 48),
    LayerSpec("importance_net.decoder.3", TRANSPOSED_CONVOLUTION, 96, 48),
    LayerSpec("importance_net.decoder.4", TRANSPOSED_CONVOLUTION, 96, 48),
    LayerSpec("importance_net.quarter_head.conv", CONVOLUTION, 96, 5),
    LayerSpec("importance_net.half_head.conv", CONVOLUTION, 96, 5),
    LayerSpec("importance_net.full_head.conv", CONVOLUTION, 96, 5),
)


def _state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if hasattr(checkpoint, "state_dict"):
        checkpoint = checkpoint.state_dict()
    if not isinstance(checkpoint, dict):
        raise TypeError("checkpoint must be a module or dictionary")
    for key in ("model_state_dict", "state_dict", "model"):
        candidate = checkpoint.get(key)
        if hasattr(candidate, "state_dict"):
            candidate = candidate.state_dict()
        if isinstance(candidate, dict):
            checkpoint = candidate
            break

    result: dict[str, torch.Tensor] = {}
    for key, value in checkpoint.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            continue
        while key.startswith("module.") or key.startswith("model."):
            key = key.split(".", 1)[1]
        result[key] = value.detach().cpu()
    return result


def export_checkpoint(input_path: Path, output_path: Path) -> None:
    try:
        checkpoint = torch.load(input_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(input_path, map_location="cpu")
    state = _state_dict(checkpoint)

    records: list[tuple[int, int, int, int, int, int]] = []
    payload: list[torch.Tensor] = []
    offset = 0
    for layer in LAYERS:
        try:
            weight = state[f"{layer.name}.weight"]
            bias = state[f"{layer.name}.bias"]
        except KeyError as error:
            raise KeyError(f"checkpoint is missing {error.args[0]!r}") from error

        if layer.kind == TRANSPOSED_CONVOLUTION:
            expected_weight_shape = (
                layer.input_channels, layer.output_channels, 3, 3
            )
            if tuple(weight.shape) != expected_weight_shape:
                raise ValueError(
                    f"{layer.name}.weight has shape {tuple(weight.shape)}, "
                    f"expected {expected_weight_shape}"
                )
            # Tauray uses one output-major layout for convolution and
            # transposed-convolution shaders.
            weight = weight.transpose(0, 1)
        else:
            expected_weight_shape = (
                layer.output_channels, layer.input_channels, 3, 3
            )
            if tuple(weight.shape) != expected_weight_shape:
                raise ValueError(
                    f"{layer.name}.weight has shape {tuple(weight.shape)}, "
                    f"expected {expected_weight_shape}"
                )
        expected_bias_shape = (layer.output_channels,)
        if tuple(bias.shape) != expected_bias_shape:
            raise ValueError(
                f"{layer.name}.bias has shape {tuple(bias.shape)}, "
                f"expected {expected_bias_shape}"
            )

        flat_weight = weight.to(torch.float32).contiguous().view(-1)
        flat_bias = bias.to(torch.float32).contiguous().view(-1)
        weight_offset = offset
        bias_offset = weight_offset + flat_weight.numel()
        offset = bias_offset + flat_bias.numel()
        records.append(
            (
                layer.kind,
                layer.input_channels,
                layer.output_channels,
                3,
                weight_offset,
                bias_offset,
            )
        )
        payload.extend((flat_weight, flat_bias))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as output:
        output.write(MAGIC)
        output.write(
            struct.pack(
                "<6I",
                VERSION,
                len(LAYERS),
                PREDICTOR_CHANNELS,
                FEATURE_CHANNELS,
                KERNEL_COUNT,
                CONTRACT_FULL_BEAUTY_ALBEDO,
            )
        )
        for record in records:
            output.write(struct.pack("<6I", *record))
        for tensor in payload:
            output.write(tensor.numpy().tobytes(order="C"))

    print(
        f"Exported {sum(t.numel() for t in payload):,} float32 parameters "
        f"to {output_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="TungstenMRWSKP .pt checkpoint")
    parser.add_argument("output", type=Path, help="output .mrwskp model")
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.output)


if __name__ == "__main__":
    main()

"""I/O, hashing, provenance, and safe checkpoint helpers."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


CAPTURE_SCHEMA = "tauray.stereo-oidn.capture.v1"
DATASET_SCHEMA = "tauray.stereo-oidn.dataset.v1"
TRAIN_SCHEMA = "tauray.stereo-oidn.train.v1"
EVALUATION_SCHEMA = "tauray.stereo-oidn.evaluation.v1"
EXPORT_SCHEMA = "tauray.stereo-oidn.export.v1"


class PipelineError(RuntimeError):
    """A user-actionable pipeline failure."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_json(value: object) -> str:
    return sha256_bytes(canonical_json(value))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: str | Path) -> Any:
    source = Path(path)
    try:
        return json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PipelineError(f"cannot read JSON {source}: {error}") from error


def write_json(path: str | Path, value: object) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, destination)


def seal_manifest(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return a manifest whose digest covers every field except the digest."""

    result = dict(value)
    result.pop("manifest_sha256", None)
    result["manifest_sha256"] = sha256_json(result)
    return result


def verify_manifest(value: Mapping[str, Any], expected_schema: str | None = None) -> None:
    if expected_schema is not None and value.get("schema") != expected_schema:
        raise PipelineError(
            f"expected manifest schema {expected_schema!r}, got {value.get('schema')!r}"
        )
    recorded = value.get("manifest_sha256")
    if not isinstance(recorded, str):
        raise PipelineError("manifest has no manifest_sha256")
    unhashed = dict(value)
    unhashed.pop("manifest_sha256", None)
    actual = sha256_json(unhashed)
    if recorded != actual:
        raise PipelineError(
            f"manifest digest mismatch: recorded {recorded}, computed {actual}"
        )


def read_manifest(
    path: str | Path, expected_schema: str | None = None
) -> dict[str, Any]:
    value = read_json(path)
    if not isinstance(value, dict):
        raise PipelineError(f"manifest must contain a JSON object: {path}")
    verify_manifest(value, expected_schema)
    return value


def write_manifest(path: str | Path, value: Mapping[str, Any]) -> dict[str, Any]:
    sealed = seal_manifest(value)
    write_json(path, sealed)
    return sealed


def file_record(path: str | Path, *, relative_to: str | Path | None = None) -> dict[str, Any]:
    source = Path(path).resolve()
    if not source.is_file():
        raise PipelineError(f"required file is missing: {source}")
    display = source
    if relative_to is not None:
        try:
            display = source.relative_to(Path(relative_to).resolve())
        except ValueError:
            pass
    return {
        "path": display.as_posix(),
        "bytes": source.stat().st_size,
        "sha256": sha256_file(source),
    }


def verify_file_record(record: Mapping[str, Any], root: str | Path) -> Path:
    path = Path(str(record["path"]))
    if not path.is_absolute():
        path = Path(root) / path
    path = path.resolve()
    if not path.is_file():
        raise PipelineError(f"manifest file is missing: {path}")
    expected_size = int(record.get("bytes", path.stat().st_size))
    if path.stat().st_size != expected_size:
        raise PipelineError(f"file size mismatch for {path}")
    expected_hash = record.get("sha256")
    if expected_hash and sha256_file(path) != expected_hash:
        raise PipelineError(f"file digest mismatch for {path}")
    return path


def _git_value(repo: Path, *arguments: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=repo,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def provenance(repo: str | Path | None = None) -> dict[str, Any]:
    root = Path(repo).resolve() if repo is not None else Path.cwd().resolve()
    revision = _git_value(root, "rev-parse", "HEAD")
    status = _git_value(root, "status", "--porcelain", "--untracked-files=no")
    packages = {}
    for name in ("numpy", "OpenEXR", "torch", "safetensors", "onnx", "onnxruntime"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "created_utc": utc_now(),
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "repository": str(root),
        "git_revision": revision,
        "git_dirty": bool(status) if status is not None else None,
        "packages": packages,
    }


def require_module(name: str, extra: str) -> Any:
    try:
        return importlib.import_module(name)
    except ImportError as error:
        raise PipelineError(
            f"{name} is required for this operation. Install the {extra} dependencies "
            f"with: pip install -e '.[{extra}]'"
        ) from error


def save_checkpoint(
    path: str | Path,
    state_dict: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Write weights without pickle; unsafe torch serialization is never used."""

    destination = Path(path)
    if destination.suffix != ".safetensors":
        raise PipelineError("safe checkpoints must use the .safetensors extension")
    safetensors_torch = require_module("safetensors.torch", "train")
    tensors: dict[str, Any] = {}
    for name, value in state_dict.items():
        if not hasattr(value, "detach"):
            raise PipelineError(f"checkpoint entry {name!r} is not a tensor")
        tensors[name] = value.detach().cpu().contiguous()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    encoded_metadata = {
        "stereo_oidn": canonical_json(dict(metadata)).decode("utf-8")
    }
    safetensors_torch.save_file(tensors, str(temporary), encoded_metadata)
    os.replace(temporary, destination)
    sidecar = {
        "schema": "tauray.stereo-oidn.checkpoint.v1",
        "checkpoint": destination.name,
        "checkpoint_sha256": sha256_file(destination),
        "metadata": dict(metadata),
    }
    write_json(destination.with_suffix(destination.suffix + ".json"), sidecar)
    return sidecar


def save_training_state(
    path: str | Path,
    tensors: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Write optimizer and RNG state as safetensors plus audited JSON.

    This is deliberately separate from the model checkpoint so inference
    consumers never see optimizer keys in ``model.load_state_dict``.
    """

    destination = Path(path)
    if destination.suffix != ".safetensors":
        raise PipelineError("safe training state must use the .safetensors extension")
    safetensors_torch = require_module("safetensors.torch", "train")
    packed: dict[str, Any] = {}
    for name, value in tensors.items():
        if not hasattr(value, "detach"):
            raise PipelineError(f"training-state entry {name!r} is not a tensor")
        packed[name] = value.detach().cpu().contiguous()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    encoded_metadata = {
        "stereo_oidn_training_state": canonical_json(dict(metadata)).decode("utf-8")
    }
    safetensors_torch.save_file(packed, str(temporary), encoded_metadata)
    os.replace(temporary, destination)
    sidecar = {
        "schema": "tauray.stereo-oidn.training-state.v1",
        "training_state": destination.name,
        "training_state_sha256": sha256_file(destination),
        "metadata": dict(metadata),
    }
    write_json(destination.with_suffix(destination.suffix + ".json"), sidecar)
    return sidecar


def load_checkpoint(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    source = Path(path)
    if source.suffix != ".safetensors":
        raise PipelineError(
            "refusing an unsafe checkpoint format; provide a .safetensors file"
        )
    safetensors = require_module("safetensors", "train")
    safetensors_torch = require_module("safetensors.torch", "train")
    try:
        state = safetensors_torch.load_file(str(source), device="cpu")
        with safetensors.safe_open(str(source), framework="pt", device="cpu") as handle:
            encoded = (handle.metadata() or {}).get("stereo_oidn", "{}")
        metadata = json.loads(encoded)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise PipelineError(f"cannot load safe checkpoint {source}: {error}") from error
    sidecar_path = source.with_suffix(source.suffix + ".json")
    if sidecar_path.is_file():
        sidecar = read_json(sidecar_path)
        expected = sidecar.get("checkpoint_sha256")
        if expected and expected != sha256_file(source):
            raise PipelineError(f"checkpoint digest mismatch for {source}")
    return dict(state), dict(metadata)


def load_training_state(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load a safe optimizer/RNG companion without invoking pickle."""

    source = Path(path)
    if source.suffix != ".safetensors":
        raise PipelineError(
            "refusing an unsafe training-state format; provide a .safetensors file"
        )
    safetensors = require_module("safetensors", "train")
    safetensors_torch = require_module("safetensors.torch", "train")
    try:
        state = safetensors_torch.load_file(str(source), device="cpu")
        with safetensors.safe_open(str(source), framework="pt", device="cpu") as handle:
            encoded = (handle.metadata() or {}).get(
                "stereo_oidn_training_state", "{}"
            )
        metadata = json.loads(encoded)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise PipelineError(f"cannot load safe training state {source}: {error}") from error
    sidecar_path = source.with_suffix(source.suffix + ".json")
    if not sidecar_path.is_file():
        raise PipelineError(f"training-state sidecar is missing: {sidecar_path}")
    sidecar = read_json(sidecar_path)
    expected = sidecar.get("training_state_sha256")
    if expected != sha256_file(source):
        raise PipelineError(f"training-state digest mismatch for {source}")
    return dict(state), dict(metadata)


__all__ = [
    "CAPTURE_SCHEMA",
    "DATASET_SCHEMA",
    "EVALUATION_SCHEMA",
    "EXPORT_SCHEMA",
    "PipelineError",
    "TRAIN_SCHEMA",
    "canonical_json",
    "file_record",
    "load_checkpoint",
    "load_training_state",
    "provenance",
    "read_json",
    "read_manifest",
    "require_module",
    "save_checkpoint",
    "save_training_state",
    "seal_manifest",
    "sha256_file",
    "sha256_json",
    "verify_file_record",
    "verify_manifest",
    "write_json",
    "write_manifest",
]

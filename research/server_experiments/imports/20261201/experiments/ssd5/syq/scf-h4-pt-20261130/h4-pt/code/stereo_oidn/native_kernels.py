"""Optional CUDA implementations of the centered stereo transfer primitives.

Importing this module never invokes a compiler.  CUDA sources are loaded on the
first eligible CUDA call (or an explicit :func:`load_native_kernels` call).  A
missing compiler, disabled extension, CPU tensor, training/autograd forward, or
ONNX trace keeps using the public PyTorch implementation from ``transfers``.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any, Optional, Tuple

import torch
from torch import Tensor

from .geometry import resize_grid, resize_mask
from .transfers import (
    depth_aware_splat as _torch_depth_aware_splat,
    gather_center_to_eyes as _torch_gather_center_to_eyes,
)


_DISABLE_ENV = "TAURAY_STEREO_OIDN_DISABLE_NATIVE_KERNELS"
_VERBOSE_ENV = "TAURAY_STEREO_OIDN_NATIVE_BUILD_VERBOSE"
_JIT_MODULE_NAME = "tauray_stereo_oidn_native_kernels_v2"

_load_lock = threading.Lock()
_native_module: Any | None = None
_load_attempted = False
_load_error: BaseException | None = None


def _environment_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {
        "1",
        "on",
        "true",
        "yes",
    }


def _native_sources() -> tuple[Path, Path]:
    source_root = Path(__file__).resolve().parent / "native"
    return (
        source_root / "native_kernels.cpp",
        source_root / "native_kernels_cuda.cu",
    )


def _ensure_windows_compiler_environment() -> None:
    """Activate an installed VS 2022 toolchain for JIT builds when needed."""

    if os.name != "nt" or shutil.which("cl") is not None:
        return

    candidates: list[Path] = []
    program_files_x86 = Path(
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    )
    vswhere = (
        program_files_x86
        / "Microsoft Visual Studio"
        / "Installer"
        / "vswhere.exe"
    )
    if vswhere.is_file():
        query = subprocess.run(
            [
                str(vswhere),
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if query.returncode == 0 and query.stdout.strip():
            candidates.append(
                Path(query.stdout.strip())
                / "VC"
                / "Auxiliary"
                / "Build"
                / "vcvars64.bat"
            )

    for root in (
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")),
        program_files_x86,
    ):
        for edition in (
            "BuildTools",
            "Community",
            "Professional",
            "Enterprise",
        ):
            candidates.append(
                root
                / "Microsoft Visual Studio"
                / "2022"
                / edition
                / "VC"
                / "Auxiliary"
                / "Build"
                / "vcvars64.bat"
            )

    vcvars = next((path for path in candidates if path.is_file()), None)
    if vcvars is None:
        return
    activated = subprocess.run(
        f'call "{vcvars}" >nul && set',
        shell=True,
        check=False,
        capture_output=True,
        text=True,
        errors="replace",
    )
    if activated.returncode != 0:
        raise RuntimeError(
            f"failed to activate MSVC with {vcvars}: {activated.stderr.strip()}"
        )
    for line in activated.stdout.splitlines():
        separator = line.find("=")
        if separator > 0:
            os.environ[line[:separator]] = line[separator + 1 :]


def _load_native_extension() -> Any | None:
    """Load a prebuilt module or JIT-build it once, retaining any error."""

    global _load_attempted, _load_error, _native_module

    if _native_module is not None:
        return _native_module
    if _load_attempted:
        return None

    with _load_lock:
        if _native_module is not None:
            return _native_module
        if _load_attempted:
            return None
        _load_attempted = True

        if _environment_flag(_DISABLE_ENV):
            _load_error = RuntimeError(f"native kernels disabled by {_DISABLE_ENV}")
            return None
        if not torch.cuda.is_available():
            _load_error = RuntimeError("CUDA is unavailable")
            return None

        module_name = f"{__package__}._native_kernels"
        try:
            _native_module = importlib.import_module(module_name)
            return _native_module
        except ModuleNotFoundError as error:
            if error.name != module_name:
                _load_error = error
                return None
        except BaseException as error:  # pragma: no cover - broken binary install
            _load_error = error
            return None

        try:
            from torch.utils.cpp_extension import load

            _ensure_windows_compiler_environment()
            sources = _native_sources()
            missing = [str(path) for path in sources if not path.is_file()]
            if missing:
                raise FileNotFoundError(
                    "missing native kernel sources: " + ", ".join(missing)
                )
            extra_cflags = ["/O2"] if os.name == "nt" else ["-O3"]
            _native_module = load(
                name=_JIT_MODULE_NAME,
                sources=[str(path) for path in sources],
                extra_cflags=extra_cflags,
                extra_cuda_cflags=["-O3", "--expt-relaxed-constexpr"],
                with_cuda=True,
                verbose=_environment_flag(_VERBOSE_ENV),
            )
            return _native_module
        except BaseException as error:  # build failures must leave a safe fallback
            _load_error = error
            return None


def load_native_kernels() -> Any | None:
    """Explicitly load the optional extension, returning ``None`` on failure."""

    return _load_native_extension()


def native_kernels_available() -> bool:
    """Return whether the optional CUDA extension can be loaded."""

    return _load_native_extension() is not None


def native_kernels_load_error() -> Optional[str]:
    """Describe the retained load failure, if an attempt has failed."""

    if _load_error is None:
        return None
    return f"{type(_load_error).__name__}: {_load_error}"


def _export_or_trace_active() -> bool:
    return bool(torch.onnx.is_in_onnx_export() or torch.jit.is_tracing())


def _requires_autograd(*values: Optional[Tensor]) -> bool:
    return bool(
        torch.is_grad_enabled()
        and any(value is not None and value.requires_grad for value in values)
    )


def _normalized_route_mask(mask: Optional[Tensor]) -> Optional[Tensor]:
    """Match the native mask contract before either execution path."""

    if mask is None:
        return None
    return torch.nan_to_num(mask, nan=0.0, posinf=1.0, neginf=0.0).clamp(
        0.0, 1.0
    )


def _torch_splat_with_fp32_routing(
    values: Tensor,
    forward_grid: Tensor,
    depth: Tensor,
    mask: Optional[Tensor],
    *,
    output_size: Optional[Tuple[int, int]],
    depth_epsilon: float,
    return_support: bool,
) -> Tuple[Tensor, Tensor] | Tuple[Tensor, Tensor, Tensor]:
    """Keep deployment routing in FP32 when falling back from FP16 values."""

    feature_dtype = values.dtype
    promote = feature_dtype == torch.float16 and all(
        tensor.dtype == torch.float32
        for tensor in (forward_grid, depth)
    )
    routed_values = values.float() if promote else values
    result = _torch_depth_aware_splat(
        routed_values,
        forward_grid,
        depth,
        _normalized_route_mask(mask),
        output_size=output_size,
        depth_epsilon=depth_epsilon,
        return_support=return_support,
    )
    if not promote:
        return result
    return tuple(tensor.to(dtype=feature_dtype) for tensor in result)


def _torch_gather_with_fp32_routing(
    center: Tensor,
    center_to_eye_grid: Tensor,
    center_to_eye_mask: Optional[Tensor],
    *,
    eye_size: Optional[Tuple[int, int]],
) -> Tuple[Tensor, Tensor]:
    """Run mixed FP16/FP32 gather fallback without a grid-sample mismatch."""

    feature_dtype = center.dtype
    promote = (
        feature_dtype == torch.float16
        and center_to_eye_grid.dtype == torch.float32
    )
    routed_center = center.float() if promote else center
    output, valid = _torch_gather_center_to_eyes(
        routed_center,
        center_to_eye_grid,
        _normalized_route_mask(center_to_eye_mask),
        eye_size=eye_size,
    )
    if not promote:
        return output, valid
    return output.to(dtype=feature_dtype), valid.to(dtype=feature_dtype)


def _splat_native_eligible(
    values: Tensor,
    forward_grid: Tensor,
    depth: Tensor,
    mask: Optional[Tensor],
) -> bool:
    if _environment_flag(_DISABLE_ENV) or _export_or_trace_active():
        return False
    if _requires_autograd(values, forward_grid, depth, mask):
        return False
    if values.device.type != "cuda" or values.dtype not in {
        torch.float16,
        torch.float32,
    }:
        return False
    if values.ndim != 4 or forward_grid.ndim != 4 or depth.ndim != 4:
        return False
    batch, _, height, width = values.shape
    if forward_grid.shape != (batch, height, width, 2):
        return False
    if depth.shape != (batch, 1, height, width):
        return False
    if mask is not None and mask.shape != depth.shape:
        return False
    tensors = (forward_grid, depth) if mask is None else (forward_grid, depth, mask)
    return all(
        tensor.device == values.device
        and tensor.dtype == torch.float32
        for tensor in tensors
    )


def native_depth_aware_splat_eligible(
    values: Tensor,
    forward_grid: Tensor,
    depth: Tensor,
    mask: Optional[Tensor] = None,
) -> bool:
    """Return whether this call will execute the native CUDA splat.

    Unlike the internal shape predicate, a true result also guarantees that
    the extension has loaded successfully.  Deployment code may therefore use
    this function to implement a fail-closed ``required`` backend.
    """

    return bool(
        _splat_native_eligible(values, forward_grid, depth, mask)
        and _load_native_extension() is not None
    )


def depth_aware_splat(
    values: Tensor,
    forward_grid: Tensor,
    depth: Tensor,
    mask: Optional[Tensor] = None,
    *,
    output_size: Optional[Tuple[int, int]] = None,
    depth_epsilon: float = 1.0e-6,
    return_support: bool = False,
) -> Tuple[Tensor, Tensor] | Tuple[Tensor, Tensor, Tensor]:
    """Use the two-pass CUDA z-splat when possible, otherwise use PyTorch.

    The native fast path accepts the deployment layout ``[N,C,H,W]`` where
    ``N`` is the already-flattened eye batch.  It preserves an input
    channels-last layout and supports FP16 or FP32 feature tensors.  Routing
    fields (grid, depth, and mask) stay FP32 even when activations are FP16, so
    subpixel coordinates and hard depth decisions do not lose precision.  The
    more general ``[B,S,C,H,W]`` research API remains available through the
    fallback, which intentionally retains the public ``transfers`` semantics.
    """

    if not _splat_native_eligible(values, forward_grid, depth, mask):
        return _torch_splat_with_fp32_routing(
            values,
            forward_grid,
            depth,
            mask,
            output_size=output_size,
            depth_epsilon=depth_epsilon,
            return_support=return_support,
        )

    extension = _load_native_extension()
    if extension is None:
        return _torch_splat_with_fp32_routing(
            values,
            forward_grid,
            depth,
            mask,
            output_size=output_size,
            depth_epsilon=depth_epsilon,
            return_support=return_support,
        )

    out_h, out_w = output_size or (int(values.shape[-2]), int(values.shape[-1]))
    if out_h <= 0 or out_w <= 0:
        raise ValueError("output_size dimensions must be positive")

    output, valid, support = extension.depth_aware_splat(
        values,
        forward_grid,
        depth,
        mask,
        int(out_h),
        int(out_w),
        float(depth_epsilon),
    )
    if return_support:
        return output, valid, support
    return output, valid


def _gather_native_eligible(
    center: Tensor,
    grid: Tensor,
    mask: Optional[Tensor],
) -> bool:
    if _environment_flag(_DISABLE_ENV) or _export_or_trace_active():
        return False
    if _requires_autograd(center, grid, mask):
        return False
    if center.device.type != "cuda" or center.dtype not in {
        torch.float16,
        torch.float32,
    }:
        return False
    if center.ndim != 4 or grid.ndim != 5 or grid.shape[1] != 2:
        return False
    if grid.shape[0] != center.shape[0] or grid.shape[-1] != 2:
        return False
    expected_mask = (center.shape[0], 2, 1, grid.shape[2], grid.shape[3])
    if mask is not None and mask.shape != expected_mask:
        return False
    tensors = (grid,) if mask is None else (grid, mask)
    return all(
        tensor.device == center.device
        and tensor.dtype == torch.float32
        for tensor in tensors
    )


def native_gather_center_to_eyes_eligible(
    center: Tensor,
    center_to_eye_grid: Tensor,
    center_to_eye_mask: Optional[Tensor] = None,
    *,
    eye_size: Optional[Tuple[int, int]] = None,
) -> bool:
    """Return whether this call will execute the native CUDA gather."""

    size = eye_size or tuple(
        int(item) for item in center_to_eye_grid.shape[2:4]
    )
    try:
        grid = resize_grid(center_to_eye_grid, size)
        mask = (
            None
            if center_to_eye_mask is None
            else resize_mask(center_to_eye_mask, size)
        )
    except (TypeError, ValueError, RuntimeError):
        return False
    return bool(
        _gather_native_eligible(center, grid, mask)
        and _load_native_extension() is not None
    )


def gather_center_to_eyes(
    center: Tensor,
    center_to_eye_grid: Tensor,
    center_to_eye_mask: Optional[Tensor] = None,
    *,
    eye_size: Optional[Tuple[int, int]] = None,
) -> Tuple[Tensor, Tensor]:
    """Bilinearly gather a center field into both eyes with a CUDA fast path.

    The native deployment path accepts FP16 or FP32 center activations and
    always consumes the resized grid/mask in FP32.  Calls that do not meet that
    mixed-precision contract use the public differentiable PyTorch fallback.
    """

    size = eye_size or tuple(int(item) for item in center_to_eye_grid.shape[2:4])
    grid = resize_grid(center_to_eye_grid, size)
    mask = (
        None
        if center_to_eye_mask is None
        else resize_mask(center_to_eye_mask, size)
    )
    if not _gather_native_eligible(center, grid, mask):
        return _torch_gather_with_fp32_routing(
            center,
            center_to_eye_grid,
            center_to_eye_mask,
            eye_size=eye_size,
        )

    extension = _load_native_extension()
    if extension is None:
        return _torch_gather_with_fp32_routing(
            center,
            center_to_eye_grid,
            center_to_eye_mask,
            eye_size=eye_size,
        )

    return extension.gather_center_to_eyes(center, grid, mask)


__all__ = [
    "depth_aware_splat",
    "gather_center_to_eyes",
    "load_native_kernels",
    "native_depth_aware_splat_eligible",
    "native_gather_center_to_eyes_eligible",
    "native_kernels_available",
    "native_kernels_load_error",
]

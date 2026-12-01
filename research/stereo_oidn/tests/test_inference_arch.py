import hashlib
import json
import pytest
from stereo_oidn.inference_arch import check_library


def test_arch_is_explicit_and_matches_device(monkeypatch, tmp_path):
    lib = tmp_path / "native.so"
    lib.write_bytes(b"test library")
    monkeypatch.setattr("torch.cuda.get_device_capability", lambda: (8, 9))
    monkeypatch.delenv("SCF_CUDA_ARCH", raising=False)
    with pytest.raises(ValueError, match="Selected SM86"):
        check_library(lib)
    monkeypatch.setenv("SCF_CUDA_ARCH", "89")
    with pytest.raises(FileNotFoundError):
        check_library(lib)
    receipt = lib.with_suffix(".so.json")
    receipt.write_text(json.dumps(dict(cuda_arch="89", library_sha256=hashlib.sha256(lib.read_bytes()).hexdigest())))
    assert check_library(lib) == lib
    lib.write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        check_library(lib)
    monkeypatch.setenv("SCF_CUDA_ARCH", "90")
    with pytest.raises(ValueError, match="must be"):
        check_library(lib)


def test_sm86_legacy_default(monkeypatch, tmp_path):
    lib = tmp_path / "legacy.so"
    lib.write_bytes(b"legacy")
    monkeypatch.delenv("SCF_CUDA_ARCH", raising=False)
    monkeypatch.setattr("torch.cuda.get_device_capability", lambda: (8, 6))
    assert check_library(lib) == lib

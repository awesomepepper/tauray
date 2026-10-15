from __future__ import annotations

import json
from pathlib import Path

import pytest

import stereo_oidn.cli as cli
import stereo_oidn.train as training
from stereo_oidn.io import PipelineError
from stereo_oidn.oidn_weights import OFFICIAL_WEIGHT_REGISTRY_ID


def _initializer(*, path: str | None = "official.tza") -> dict[str, object]:
    value: dict[str, object] = {
        "registry_id": OFFICIAL_WEIGHT_REGISTRY_ID,
        "required": True,
    }
    if path is not None:
        value["path"] = path
    return value


def test_official_initializer_config_is_required_and_registry_pinned() -> None:
    expected = _initializer()
    assert training._official_initializer_config(
        {"official_initializer": expected}
    ) == expected

    for invalid in (
        None,
        {},
        {"registry_id": OFFICIAL_WEIGHT_REGISTRY_ID, "required": False},
        {"registry_id": "another-registry", "required": True},
        {
            "registry_id": OFFICIAL_WEIGHT_REGISTRY_ID,
            "required": True,
            "path": "",
        },
    ):
        with pytest.raises(PipelineError):
            training._official_initializer_config(
                {"official_initializer": invalid}
            )


def test_resume_lineage_validation_is_metadata_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = {"source": {"registry_id": OFFICIAL_WEIGHT_REGISTRY_ID}}
    calls: list[tuple[object, str | None]] = []

    def validate(value, *, model_id=None):
        calls.append((value, model_id))
        return value

    monkeypatch.setattr(
        training, "validate_official_initialization_record", validate
    )
    assert training._require_resume_initialization(
        {"initialization": record}, "adapter-h4", OFFICIAL_WEIGHT_REGISTRY_ID
    ) == record
    assert calls == [(record, "adapter-h4")]

    with pytest.raises(PipelineError, match="no official OIDN initialization"):
        training._require_resume_initialization(
            {}, "mono", OFFICIAL_WEIGHT_REGISTRY_ID
        )
    with pytest.raises(PipelineError, match="registry_id does not match"):
        training._require_resume_initialization(
            {"initialization": record}, "mono", "another-registry"
        )


def test_train_cli_forwards_only_an_explicit_local_initial_archive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_train(config, **kwargs):
        captured["config"] = config
        captured.update(kwargs)
        return Path("checkpoint.safetensors")

    monkeypatch.setattr(cli, "train_model", fake_train)
    args = cli.make_parser().parse_args(
        ["train", "--config", "smoke", "--initial-weights", "D:/weights.tza"]
    )
    cli.dispatch(args)
    assert captured["initial_weights"] == "D:/weights.tza"
    assert captured["resume"] is None


def test_fresh_profile_without_local_archive_fails_before_dataset_io() -> None:
    config = Path(__file__).resolve().parents[1] / "configs" / "smoke.json"
    with pytest.raises(PipelineError, match="fresh training requires.*--initial-weights"):
        training.train_model(config)


def test_smoke_and_formal_profiles_require_an_unbound_cleanaux_initializer() -> None:
    config_root = Path(__file__).resolve().parents[1] / "configs"
    for profile in ("smoke", "formal"):
        value = json.loads(
            (config_root / f"{profile}.json").read_text(encoding="utf-8")
        )
        initializer = value["training"]["official_initializer"]
        assert initializer["registry_id"] == OFFICIAL_WEIGHT_REGISTRY_ID
        assert initializer["required"] is True
        assert "path" not in initializer
        assert value["export"]["require_official_initializer"] is True

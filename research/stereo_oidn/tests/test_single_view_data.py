from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from stereo_oidn.cli import dispatch, make_parser
from stereo_oidn.dataset import StereoDataset, stereo_collate_torch, verify_dataset_archives
from stereo_oidn.evaluate import evaluate_models, sample_metrics
from stereo_oidn.io import DATASET_SCHEMA, PipelineError, load_checkpoint, read_manifest
from stereo_oidn.single_view import IMAGE_SCHEMA, preprocess_single_view
from stereo_oidn.train import (
    DEFAULT_INPUT_CONTRACT, _loss_components, _objective, batch_to_torch,
    build_model, train_model, training_dataset_fields, validate_dataset_for_model,
)


torch.set_num_threads(1)


def image_list(tmp_path: Path) -> Path:
    rng = np.random.default_rng(7)
    records = []
    for index, split in enumerate(("train", "validation", "test")):
        target = rng.uniform(0.1, 2.0, (3, 17, 19)).astype(np.float32)
        normal = np.zeros_like(target)
        normal[2] = -1
        record = {"id": f"image-{index}", "scene": f"scene-{index}", "split": split,
                  "seed": 1, "reference_seed": 2, "spp": 1, "reference_spp": 512, "frame": 0}
        for name, array in {"color": target * 0.9, "albedo": target * 0.4,
                            "normal": normal, "target": target}.items():
            path = tmp_path / f"{index}-{name}.npy"
            np.save(path, array)
            record[name] = path.name
        records.append(record)
    source = tmp_path / "images.json"
    source.write_text(json.dumps({
        "schema": IMAGE_SCHEMA, "radiometric_domain": "linear_hdr", "clean_aux": True,
        "normal_space": "world", "exposure_convention": "unity_linear_exposure_no_autoexposure",
        "samples": records,
    }), encoding="utf-8")
    return source


def test_cli_import_crops_alignment_scene_isolation_and_hashes(tmp_path):
    source = image_list(tmp_path)
    path = dispatch(make_parser().parse_args([
        "preprocess", "--single-view-manifest", str(source), "--output-root", str(tmp_path / "dataset"),
        "--patch-size", "16",
    ]))
    manifest = read_manifest(path, DATASET_SCHEMA)
    assert manifest["view_contract"] == "single-view"
    assert len(manifest["samples"]) == 12
    assert all("reuse" not in record and "geometry_archive" not in record for record in manifest["samples"])
    fields = training_dataset_fields(path, manifest, "residual-experts-oidn")
    assert not fields.geometry and not fields.static
    dataset = StereoDataset(path, split="train", fields=fields)
    item = dataset[3]
    assert item["color"].shape == (3, 16, 16)
    original = np.load(tmp_path / "0-target.npy")
    np.testing.assert_array_equal(item["target"], original[:, 1:17, 3:19])
    np.testing.assert_allclose(item["color"], item["target"] * 0.9)
    assert verify_dataset_archives(path)["unique_archives"] == 12
    archive = path.parent / manifest["samples"][0]["sample_archive"]["path"]
    archive.write_bytes(b"corrupt")
    with pytest.raises(PipelineError):
        verify_dataset_archives(path)


def test_rgb_exr_import_preserves_signed_normals_and_hdr(tmp_path):
    OpenEXR = pytest.importorskip("OpenEXR")
    Imath = pytest.importorskip("Imath")
    source = image_list(tmp_path)
    value = json.loads(source.read_text())
    for record in value["samples"]:
        for name in ("color", "albedo", "normal", "target"):
            array = np.load(tmp_path / record[name])
            path = (tmp_path / record[name]).with_suffix(".exr")
            header = OpenEXR.Header(array.shape[2], array.shape[1])
            header["channels"] = {channel: Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))
                                  for channel in "RGB"}
            output = OpenEXR.OutputFile(str(path), header)
            try:
                output.writePixels({channel: array[i].tobytes() for i, channel in enumerate("RGB")})
            finally:
                output.close()
            record[name] = path.name
    source.write_text(json.dumps(value), encoding="utf-8")
    path = preprocess_single_view(source, tmp_path / "exr-data")
    item = StereoDataset(path, split="train")[0]
    np.testing.assert_array_equal(item["normal"][2], -np.ones((17, 19), np.float32))
    assert item["target"].max() > 1.0
    with pytest.raises(PipelineError, match="must be empty"):
        preprocess_single_view(source, path.parent)


@pytest.mark.parametrize("invalid", ["leakage", "same_seed", "spp", "nan", "shape", "albedo", "normal", "domain"])
def test_import_rejects_invalid_training_data(tmp_path, invalid):
    source = image_list(tmp_path)
    value = json.loads(source.read_text())
    if invalid == "leakage":
        value["samples"][1]["scene"] = value["samples"][0]["scene"]
    elif invalid == "same_seed":
        value["samples"][0]["reference_seed"] = 1
    elif invalid == "spp":
        value["samples"][0]["reference_spp"] = 1
    elif invalid == "domain":
        value["radiometric_domain"] = "srgb"
    else:
        field = invalid if invalid in {"albedo", "normal"} else "color"
        path = tmp_path / value["samples"][0][field]
        array = np.load(path)
        if invalid == "shape":
            array = array[:, :-1]
        else:
            array[:] = np.nan if invalid == "nan" else 2.0
        np.save(path, array)
    source.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(PipelineError):
        preprocess_single_view(source, tmp_path / "out")


@pytest.mark.parametrize("model_id", ["mono", "residual-experts-oidn"])
def test_geometry_free_native_odd_image_training_and_model_guard(tmp_path, model_id):
    path = preprocess_single_view(image_list(tmp_path), tmp_path / "data")
    manifest = validate_dataset_for_model(path, model_id)
    fields = training_dataset_fields(path, manifest, model_id)
    batch = stereo_collate_torch([StereoDataset(path, split="train", fields=fields)[0]])
    value, target, geometry = batch_to_torch(batch, "cpu", geometry_fields=())
    assert value.shape == (1, 9, 17, 19)
    model, _ = build_model(model_id)
    prediction, losses = _loss_components(
        _objective({}), model, model_id, value, target, geometry,
        swap_training=True, input_contract=DEFAULT_INPUT_CONTRACT,
    )
    assert prediction.shape == target.shape
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    for name in ("residual_consistency", "swap", "fallback", "gate"):
        assert losses[name].item() == 0
    with pytest.raises(PipelineError, match="requires stereo data"):
        validate_dataset_for_model(path, "decision")
    metrics = sample_metrics(target[0].numpy(), target[0].numpy(), {})
    assert metrics["mse"] == 0 and np.isnan(metrics["left_psnr"])


_WEIGHTS = Path(r"F:\stereo-oidn-formal\official\oidn-2.5.1\rt_hdr_calb_cnrm.tza")


@pytest.mark.skipif(not _WEIGHTS.is_file(), reason="pinned official archive is external")
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable"))])
def test_real_single_view_train_resume_evaluate(tmp_path, device):
    path = preprocess_single_view(image_list(tmp_path), tmp_path / "data")
    config = json.loads((Path(__file__).parents[1] / "configs/residual_experts.json").read_text())
    config["training"].update(epochs=1, max_steps=1)
    config["evaluation"].update(bootstrap_replicates=20)
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(config), encoding="utf-8")
    checkpoints = []
    for model_id in ("mono", "residual-experts-oidn"):
        run = tmp_path / model_id
        checkpoint = train_model(cfg, dataset_manifest=path, output_root=run,
                                 model_id=model_id, device=device, initial_weights=_WEIGHTS)
        checkpoints.append(f"{model_id}={checkpoint}")
    config["training"]["epochs"] = 2
    cfg.write_text(json.dumps(config), encoding="utf-8")
    run = tmp_path / "residual-experts-oidn"
    train_model(cfg, dataset_manifest=path, output_root=run, device=device, resume=run / "last.safetensors")
    state, metadata = load_checkpoint(run / "last.safetensors")
    assert metadata["epoch"] == 1 and len(metadata["history"]) == 2
    assert metadata["dataset_projection"]["geometry"] == []
    assert any(torch.count_nonzero(v) for k, v in state.items() if k.startswith("experts.") and k.endswith("bias"))
    report = evaluate_models(cfg, dataset_manifest=path, output_root=tmp_path / "eval",
                             checkpoint=checkpoints, device=device)
    summary = read_manifest(report)
    assert summary["rows"] == 3
    assert summary["inputs"]["view_contract"] == "single-view"
    assert all(row["denoiser"] != "stereo" for row in summary["aggregates"])
    assert summary["paired_bootstrap"]
    assert summary["promotion_decisions"] == []
    assert "ms/image" in (report.parent / "report.md").read_text()

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from stereo_oidn import (
    COMBINATION_MODEL_IDS,
    EXACT_COMBINATION_MODEL_IDS,
    FORMAL_MODEL_IDS,
    MODEL_IDS,
    SINGLE_MODEL_IDS,
    SINGLE_VIEW_MODEL_IDS,
    model_components,
)
from stereo_oidn.cli import make_parser
from stereo_oidn.dataset import (
    StereoDataset,
    split_scenes,
    validate_sample_records,
    verify_dataset_archives,
)
from stereo_oidn.evaluate import (
    decision_best_hard_route,
    evaluate_models,
    paired_bootstrap,
    parse_checkpoint_overrides,
    sample_metrics,
    write_reports,
)
from stereo_oidn.export import export_input_names
from stereo_oidn.io import (
    DATASET_SCHEMA,
    EVALUATION_SCHEMA,
    PipelineError,
    file_record,
    load_checkpoint,
    load_training_state,
    read_manifest,
    save_checkpoint,
    write_manifest,
)
from stereo_oidn.preprocess import (
    SYNCHRONOUS_AOV_KEYS,
    build_center_splat,
    build_safety_masks,
    build_validated_correspondence,
    read_surface_keys,
)
from stereo_oidn.oidn_weights import OFFICIAL_WEIGHT_REGISTRY_ID
from stereo_oidn.train import (
    DEFAULT_INPUT_CONTRACT,
    _loss_components,
    _objective,
    decode_model_output,
    normalize_model_features,
    resolve_checkpoint_model_id,
    resolve_model_output_root,
    train_model,
    validate_dataset_for_model,
)


def test_scene_split_is_deterministic_and_leakage_free() -> None:
    scenes = [f"scene-{index}" for index in range(12)]
    first = split_scenes(scenes, seed=41)
    second = split_scenes(reversed(scenes), seed=41)
    assert first == second
    assert set(first) == set(scenes)
    assert set(first.values()) == {"train", "validation", "test"}


def test_manifest_digest_detects_mutation(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    write_manifest(path, {"schema": DATASET_SCHEMA, "samples": []})
    read_manifest(path, DATASET_SCHEMA)
    value = json.loads(path.read_text(encoding="utf-8"))
    value["samples"].append({"id": "changed"})
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(PipelineError, match="digest mismatch"):
        read_manifest(path, DATASET_SCHEMA)


def test_dataset_merges_static_geometry_and_sample_archives(tmp_path: Path) -> None:
    static = tmp_path / "static.npz"
    geometry = tmp_path / "geometry.npz"
    off = tmp_path / "off.npz"
    on = tmp_path / "on.npz"
    np.savez(static, target=np.ones((2, 3, 2, 2), np.float32))
    np.savez(
        geometry,
        target_to_source_mask=np.ones((2, 1, 2, 2), np.float32),
    )
    np.savez(off, color=np.zeros((2, 3, 2, 2), np.float32))
    np.savez(on, color=np.ones((2, 3, 2, 2), np.float32))
    common = {
        "scene": "scene",
        "seed": 7,
        "frame": 2,
        "split": "train",
        "static_archive": file_record(static, relative_to=tmp_path),
        "geometry_archive": file_record(geometry, relative_to=tmp_path),
    }
    samples = [
        {
            **common,
            "id": "scene__s7__f2__reuse-off",
            "reuse": "off",
            "sample_archive": file_record(off, relative_to=tmp_path),
        },
        {
            **common,
            "id": "scene__s7__f2__reuse-on",
            "reuse": "on",
            "sample_archive": file_record(on, relative_to=tmp_path),
        },
    ]
    validate_sample_records(samples)
    manifest = tmp_path / "dataset_manifest.json"
    write_manifest(manifest, {"schema": DATASET_SCHEMA, "samples": samples})
    dataset = StereoDataset(manifest, split="train", reuse="on", verify_hashes=True)
    assert len(dataset) == 1
    item = dataset[0]
    assert np.all(item["color"] == 1)
    assert np.all(item["target"] == 1)
    assert np.all(item["target_to_source_mask"] == 1)
    verification = verify_dataset_archives(manifest, splits=("train",))
    assert verification["status"] == "pass"
    assert verification["unique_archives"] == 4
    off.write_bytes(off.read_bytes() + b"corrupt")
    with pytest.raises(PipelineError, match="size mismatch|digest mismatch"):
        verify_dataset_archives(manifest, splits=("train",))


def _identity_camera() -> dict[str, np.ndarray]:
    identity = np.eye(4, dtype=np.float64)
    return {
        "projection": identity,
        "inverse_projection": identity,
        "view": identity,
        "inverse_view": identity,
    }


def test_validated_correspondence_exposes_independent_taps() -> None:
    height, width = 5, 6
    depth = np.full((1, height, width), 0.5, np.float32)
    normal = np.zeros((3, height, width), np.float32)
    normal[2] = 1
    material = np.zeros((4, height, width), np.float32)
    material[1] = 0.5
    key = np.zeros((2, height, width), np.uint32)
    key[0] = 3
    key[1] = 9
    result = build_validated_correspondence(
        target_depth=depth,
        target_flat_normal=normal,
        target_material=material,
        target_key=key,
        target_camera=_identity_camera(),
        source_depth=depth,
        source_flat_normal=normal,
        source_material=material,
        source_key=key,
        source_camera=_identity_camera(),
    )
    assert result["grid"].shape == (height, width, 2)
    assert result["tap_weights"].shape == (4, height, width)
    assert result["tap_validity"].shape == (4, height, width)
    assert result["coverage"].shape == (1, height, width)
    assert np.allclose(result["tap_weights"][:, 1, 1].sum(), 1.0)
    assert result["hard_mask"][0, 1, 1] == 1
    assert result["hard_mask"][0, -1, -1] == 0


def test_center_splat_identity_contract() -> None:
    height, width = 3, 4
    y, x = np.meshgrid(
        (np.arange(height) + 0.5) * 2 / height - 1,
        (np.arange(width) + 0.5) * 2 / width - 1,
        indexing="ij",
    )
    grid = np.stack((x, y), axis=-1).astype(np.float32)
    stereo_grid = np.stack((grid, grid))
    mask = np.ones((2, 1, height, width), np.float32)
    splat, validity = build_center_splat(stereo_grid, mask)
    assert np.allclose(splat, stereo_grid)
    assert np.array_equal(validity, mask)


def test_safety_mask_forces_mirror_transmission_and_occlusion_risk() -> None:
    material = np.zeros((2, 4, 1, 3), np.float32)
    material[:, 1] = 0.5
    material[0, 1, 0, 0] = 0.05
    material[0, 3, 0, 1] = 0.2
    material[1, 2, 0, 0] = 0.25  # Packed IOR is not transmittance.
    hard = np.ones((2, 1, 1, 3), np.float32)
    hard[0, 0, 0, 2] = 0
    confidence = np.full_like(hard, 0.8)
    safe, risk = build_safety_masks(material, hard, confidence)
    assert np.all(safe[0, 0, 0] == 0)
    assert np.all(risk[0, 0, 0] == 1)
    assert set(np.unique(safe)) <= {0.0, 1.0}
    assert safe[1, 0, 0, 0] == pytest.approx(1.0)
    assert risk[1, 0, 0, 0] == pytest.approx(0.2)


def test_synchronous_stage_aov_names_are_stable() -> None:
    assert SYNCHRONOUS_AOV_KEYS == {
        "beauty",
        "albedo",
        "shading_normal",
        "flat_normal",
        "depth",
        "material",
        "confidence",
        "surface_key",
    }


def test_surface_key_header_is_validated(tmp_path: Path) -> None:
    width, height, frame, eye = 3, 2, 8, 1
    header = bytearray(96)
    header[:8] = b"TRSKEY1\0"
    struct.pack_into("<IIIIII", header, 8, 1, 96, width, height, 2, 1)
    struct.pack_into("<II", header, 32, frame, eye)
    values = np.arange(width * height * 2, dtype="<u4")
    path = tmp_path / "surface_key.u32"
    path.write_bytes(bytes(header) + values.tobytes())
    loaded = read_surface_keys(path, width=width, height=height, frame=frame, eye=eye)
    assert loaded.shape == (2, height, width)
    assert int(loaded[1, -1, -1]) == values[-1]


def test_reports_contain_four_grid_and_paired_bootstrap(tmp_path: Path) -> None:
    rows = []
    for scene_index, scene in enumerate(("a", "b")):
        for reuse in ("off", "on"):
            sample_id = f"{scene}-{reuse}"
            for model, scale in (("mono", 1.0), ("adapter-h4", 0.8)):
                rows.append(
                    {
                        "sample_id": sample_id,
                        "scene": scene,
                        "seed": scene_index,
                        "frame": 0,
                        "reuse": reuse,
                        "denoiser": "mono" if model == "mono" else "stereo",
                        "model_id": model,
                        "mse": scale,
                        "mae": scale,
                        "psnr": 10.0 / scale,
                        "ms_ssim": 1.0 - scale * 0.1,
                        "left_psnr": 10.0 / scale,
                        "right_psnr": 10.0 / scale,
                        "left_ms_ssim": 1.0 - scale * 0.1,
                        "right_ms_ssim": 1.0 - scale * 0.1,
                        "residual_bce": scale,
                        "depth_edge_rmse": scale,
                        "disocclusion_rmse": scale,
                        "glossy_rmse": scale,
                        "swap_error": 0.0,
                        "gate_mean": 0.1,
                        "gate_p95": 0.2,
                        "gate_open_fraction": 0.0,
                        "peak_vram_mb": 10.0,
                        "inference_ms": 1.0,
                    }
                )
    comparison = paired_bootstrap(
        rows,
        baseline="mono",
        candidate="adapter-h4",
        reuse="off",
        metric="mse",
        replicates=100,
        seed=5,
    )
    assert comparison["mean_delta_candidate_minus_baseline"] < 0
    summary_path = write_reports(rows, tmp_path, bootstrap_replicates=100)
    summary = read_manifest(summary_path, EVALUATION_SCHEMA)
    assert summary["four_grid"]["off"]["mono"]
    assert summary["four_grid"]["on"]["stereo"]
    assert summary["promotion_decisions"][0]["decision"] == "promote"
    assert (tmp_path / "metrics.csv").is_file()
    assert (tmp_path / "report.md").is_file()
    with pytest.raises(PipelineError, match="too few paired scene units"):
        write_reports(
            rows,
            tmp_path / "formal",
            bootstrap_replicates=100,
            require_four_grid=True,
            min_paired_scenes=3,
        )


def test_difficult_region_and_per_eye_metrics_are_reported() -> None:
    prediction = np.zeros((2, 3, 3, 4), np.float32)
    target = np.ones_like(prediction)
    y, x = np.meshgrid(
        (np.arange(3) + 0.5) * 2 / 3 - 1,
        (np.arange(4) + 0.5) * 2 / 4 - 1,
        indexing="ij",
    )
    grid = np.stack((x, y), axis=-1).astype(np.float32)
    mask = np.ones((2, 1, 3, 4), np.float32)
    mask[:, :, 0, 0] = 0
    depth = np.zeros((2, 1, 3, 4), np.float32)
    depth[:, :, :, 2:] = 2.0
    material = np.zeros((2, 4, 3, 4), np.float32)
    material[:, 1] = 0.1
    metrics = sample_metrics(
        prediction,
        target,
        {
            "target_to_source_grid": np.stack((grid, grid)),
            "target_to_source_mask": mask,
            "depth": depth,
            "material": material,
        },
    )
    assert metrics["left_psnr"] == pytest.approx(metrics["right_psnr"])
    assert 0.0 <= metrics["ms_ssim"] <= 1.0
    assert metrics["depth_edge_rmse"] == pytest.approx(1.0)
    assert metrics["disocclusion_rmse"] == pytest.approx(1.0)
    assert metrics["glossy_rmse"] == pytest.approx(1.0)


def test_model_ids_and_onnx_geometry_inputs_are_canonical() -> None:
    assert FORMAL_MODEL_IDS[-1] == "centered-trunk-h4-splat"
    assert "centered-trunk-h2-splat" in MODEL_IDS
    assert "centered-trunk-h2-splat" not in FORMAL_MODEL_IDS
    assert "centered-h8-h16-exact" in MODEL_IDS
    assert "centered-h8-h16-exact" not in FORMAL_MODEL_IDS
    assert MODEL_IDS == (
        *SINGLE_MODEL_IDS,
        *COMBINATION_MODEL_IDS,
        *EXACT_COMBINATION_MODEL_IDS,
        *SINGLE_VIEW_MODEL_IDS,
    )
    assert SINGLE_VIEW_MODEL_IDS == ("residual-experts-oidn",)
    assert len(COMBINATION_MODEL_IDS) == 4
    assert [model_components(model_id) for model_id in COMBINATION_MODEL_IDS] == [
        frozenset({"decision", "adapter"}),
        frozenset({"decision", "centered"}),
        frozenset({"adapter", "centered"}),
        frozenset({"decision", "adapter", "centered"}),
    ]
    assert all(not model_id.endswith("-exact") for model_id in COMBINATION_MODEL_IDS)
    assert len(EXACT_COMBINATION_MODEL_IDS) == 3
    assert "eye_to_center_grid" in export_input_names("centered-h8-h16-exact")
    parser = make_parser()
    parsed = parser.parse_args(
        ["train", "--model-id", "centered-h8-h16-exact"]
    )
    assert parsed.model_id == "centered-h8-h16-exact"


def test_model_output_template_is_isolated_and_rejects_unknown_fields(
    tmp_path: Path,
) -> None:
    template = tmp_path / "training" / "{model_id}"
    assert resolve_model_output_root(template, "decision") == (
        tmp_path / "training" / "decision"
    ).resolve()
    with pytest.raises(PipelineError, match="supports only"):
        resolve_model_output_root(tmp_path / "{scene}" / "{model_id}", "mono")


def test_repeatable_checkpoint_overrides_are_explicit_and_order_independent() -> None:
    tagged = [f"{model_id}=C:/weights/{model_id}.safetensors" for model_id in MODEL_IDS]
    parsed = make_parser().parse_args(
        [
            "evaluate",
            "--checkpoint",
            tagged[0],
            "--checkpoint",
            tagged[1],
        ]
    )
    assert parsed.checkpoint == tagged[:2]
    specifications = parse_checkpoint_overrides(tagged)
    assert specifications is not None
    assert [item["model_id"] for item in specifications] == list(MODEL_IDS)
    assert specifications[0]["path"] == "C:/weights/mono.safetensors"
    with pytest.raises(PipelineError, match="must use MODEL_ID=PATH"):
        parse_checkpoint_overrides(["first.safetensors", "second.safetensors"])


def test_profiles_register_isolated_runs_and_formal_evaluation_checkpoints() -> None:
    config_root = Path(__file__).resolve().parents[1] / "configs"
    for profile in ("smoke", "formal"):
        value = json.loads((config_root / f"{profile}.json").read_text(encoding="utf-8"))
        assert "{model_id}" in value["training"]["output_root"]
        assert value["training"]["verify_hashes"] is True
        specifications = value["evaluation"]["checkpoints"]
        assert [item["model_id"] for item in specifications] == list(
            FORMAL_MODEL_IDS
        )
        assert len({item["path"] for item in specifications}) == len(
            FORMAL_MODEL_IDS
        )
        assert value["evaluation"]["verify_hashes"] is True
        assert value["evaluation"]["min_paired_scenes"] == (
            3 if profile == "formal" else 0
        )


def test_split_ablation_profile_compares_only_h4_and_h2_nonformally() -> None:
    config_root = Path(__file__).resolve().parents[1] / "configs"
    value = json.loads(
        (config_root / "split_ablation.json").read_text(encoding="utf-8")
    )
    assert value["training"]["model_id"] == "centered-trunk-h2-splat"
    assert value["training"]["dataset_manifest"] == (
        "result/stereo-oidn/datasets/formal/dataset_manifest.json"
    )
    evaluation = value["evaluation"]
    assert evaluation["split"] == "test"
    assert evaluation["require_four_grid"] is False
    assert evaluation["include_no_denoise"] is False
    assert [item["model_id"] for item in evaluation["checkpoints"]] == [
        "centered-trunk-h4-splat",
        "centered-trunk-h2-splat",
    ]
    assert value["export"]["model_id"] == "centered-trunk-h2-splat"


def test_formal_renderer_profile_has_three_held_out_scene_units() -> None:
    repo = Path(__file__).resolve().parents[3]
    profile = json.loads(
        (repo / "data/experiments/stereo_oidn_formal.json").read_text(
            encoding="utf-8"
        )
    )
    scenes = [str(item["name"]) for item in profile["scenes"]]
    assignment = split_scenes(scenes, seed=int(profile["split_seed"]))
    assert len(scenes) == 18
    assert len(profile["seeds"]) == 8
    assert [*assignment.values()].count("train") == 12
    assert [*assignment.values()].count("validation") == 3
    assert [*assignment.values()].count("test") == 3
    assert sorted(scene for scene, split in assignment.items() if split == "test") == [
        "bathroom",
        "cornell-caustic",
        "kitchen",
    ]


def test_safe_checkpoint_rejects_pickle_extension(tmp_path: Path) -> None:
    with pytest.raises(PipelineError, match="safetensors"):
        save_checkpoint(tmp_path / "weights.pt", {}, {})


def test_public_linear_hdr_pu_round_trip() -> None:
    torch = pytest.importorskip("torch")
    from stereo_oidn.losses import pu_decode, pu_encode

    value = torch.tensor([0.0, 0.001, 1.0, 100.0], dtype=torch.float32)
    restored = pu_decode(pu_encode(value))
    assert torch.allclose(restored, value, rtol=2e-5, atol=2e-6)


def test_oidn_normal_preprocessing_maps_zero_to_midpoint() -> None:
    torch = pytest.importorskip("torch")
    color = torch.zeros(1, 2, 3, 1, 2)
    albedo = torch.zeros_like(color)
    normal = torch.zeros_like(color)
    normal[:, :, 0, 0, 1] = 2.0
    features = normalize_model_features(
        color, albedo, normal, DEFAULT_INPUT_CONTRACT
    )
    encoded_normal = features[:, :, 6:9]
    assert torch.all(encoded_normal[:, :, :, 0, 0] == 0.5)
    assert torch.all(encoded_normal[:, :, 0, 0, 1] == 1.0)
    assert torch.all(encoded_normal[:, :, 1:, 0, 1] == 0.5)


def test_oidn_input_clamps_pu_but_output_preserves_superwhite_hdr() -> None:
    torch = pytest.importorskip("torch")
    color = torch.full((1, 2, 3, 1, 1), 1.0e20)
    albedo = torch.zeros_like(color)
    normal = torch.zeros_like(color)
    features = normalize_model_features(
        color, albedo, normal, DEFAULT_INPUT_CONTRACT
    )
    assert torch.all(features[:, :, :3] == 1.0)
    decoded = decode_model_output(
        torch.full((1, 2, 3, 1, 1), 1.1), DEFAULT_INPUT_CONTRACT
    )
    assert torch.all(decoded > 65_504.0)


def test_checkpoint_model_id_rejects_exact_splat_mismatch() -> None:
    with pytest.raises(PipelineError, match="model_id mismatch"):
        resolve_checkpoint_model_id(
            "centered-h8-h16-exact",
            {"model_id": "centered-h8-h16-splat"},
            operation="export",
        )


def test_exact_model_preflight_requires_all_maps(tmp_path: Path) -> None:
    geometry = tmp_path / "geometry.npz"
    static = tmp_path / "static.npz"
    sample = tmp_path / "sample.npz"
    np.savez(geometry, eye_to_center_grid=np.zeros((2, 2, 2, 2), np.float32))
    np.savez(static, target=np.zeros((2, 3, 2, 2), np.float32))
    np.savez(sample, color=np.zeros((2, 3, 2, 2), np.float32))
    records = []
    for reuse in ("off", "on"):
        records.append(
            {
                "id": f"scene__s1__f0__reuse-{reuse}",
                "scene": "scene",
                "seed": 1,
                "frame": 0,
                "reuse": reuse,
                "split": "train",
                "geometry_archive": file_record(geometry, relative_to=tmp_path),
                "static_archive": file_record(static, relative_to=tmp_path),
                "sample_archive": file_record(sample, relative_to=tmp_path),
            }
        )
    manifest = tmp_path / "dataset.json"
    write_manifest(
        manifest,
        {
            "schema": DATASET_SCHEMA,
            "geometry_contract": {
                "exact_center_available": {
                    "all": True,
                    "per_scene": {"scene": True},
                }
            },
            "samples": records,
        },
    )
    with pytest.raises(PipelineError, match="missing maps"):
        validate_dataset_for_model(
            manifest, "centered-h8-h16-exact", splits=("train",)
        )


def test_pu_reconstruction_optimizes_raw_network_output() -> None:
    torch = pytest.importorskip("torch")
    from torch import nn
    from stereo_oidn.geometry import GeometryBundle

    class ConstantMono(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.value = nn.Parameter(torch.full((1, 3, 1, 1), -0.25))

        def forward(self, features, *, return_debug=False):
            output = self.value.expand(features.shape[0], 3, *features.shape[-2:])
            return (output, {}) if return_debug else output

    model = ConstantMono()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    objective = _objective(
        {"loss_weights": {"residual_consistency": 0, "swap": 0, "fallback": 0, "gate": 0}}
    )
    features = torch.zeros(1, 2, 9, 8, 8)
    target = torch.ones(1, 2, 3, 8, 8)
    geometry = GeometryBundle()

    def loss_value(backward: bool) -> float:
        _, components = _loss_components(
            objective,
            model,
            "mono",
            features,
            target,
            geometry,
            swap_training=False,
            input_contract=DEFAULT_INPUT_CONTRACT,
        )
        if backward:
            optimizer.zero_grad(set_to_none=True)
            components["total"].backward()
            optimizer.step()
        return float(components["reconstruction"].detach())

    initial = loss_value(False)
    for _ in range(6):
        loss_value(True)
    assert loss_value(False) < initial


def test_decision_best_hard_route_selects_reference_matching_expert() -> None:
    torch = pytest.importorskip("torch")
    from stereo_oidn.losses import pu_encode

    reference = torch.ones(1, 2, 3, 2, 2)
    base = pu_encode(torch.zeros_like(reference))
    experts = torch.zeros(1, 2, 4, 3, 2, 2)
    experts[:, :, 2] = pu_encode(reference) - base
    learned = torch.zeros_like(reference)
    hard_route = decision_best_hard_route(
        {"base": base, "target_experts": experts},
        reference,
        DEFAULT_INPUT_CONTRACT,
    )
    learned_mse = (learned - reference).square().mean(dim=(1, 2, 3, 4))
    assert hard_route is not None
    assert torch.all(hard_route <= learned_mse)


def test_decision_best_hard_route_is_not_a_soft_mixture_upper_bound() -> None:
    torch = pytest.importorskip("torch")
    from stereo_oidn.losses import pu_encode

    reference = torch.ones(1, 2, 3, 1, 1)
    base = pu_encode(torch.zeros_like(reference))
    experts = torch.zeros(1, 2, 4, 3, 1, 1)
    experts[:, :, 1] = pu_encode(torch.full_like(reference, 2.0)) - base
    hard_route = decision_best_hard_route(
        {"base": base, "target_experts": experts},
        reference,
        DEFAULT_INPUT_CONTRACT,
    )
    perfect_soft_mixture_mse = torch.zeros(1)
    assert hard_route is not None
    assert torch.all(hard_route > perfect_soft_mixture_mse)


def _tiny_training_dataset(tmp_path: Path) -> Path:
    static = tmp_path / "train-static.npz"
    np.savez(static, target=np.ones((2, 3, 8, 8), np.float32))
    samples = []
    for reuse, color_value in (("off", 0.1), ("on", 0.2)):
        archive = tmp_path / f"train-{reuse}.npz"
        np.savez(
            archive,
            color=np.full((2, 3, 8, 8), color_value, np.float32),
            albedo=np.full((2, 3, 8, 8), 0.5, np.float32),
            normal=np.zeros((2, 3, 8, 8), np.float32),
        )
        samples.append(
            {
                "id": f"scene__s1__f0__reuse-{reuse}",
                "scene": "scene",
                "seed": 1,
                "frame": 0,
                "reuse": reuse,
                "split": "train",
                "static_archive": file_record(static, relative_to=tmp_path),
                "sample_archive": file_record(archive, relative_to=tmp_path),
            }
        )
    manifest = tmp_path / "train-dataset.json"
    write_manifest(manifest, {"schema": DATASET_SCHEMA, "samples": samples})
    return manifest


def test_legacy_dataset_cannot_silently_train_centered_splat(tmp_path: Path) -> None:
    dataset = _tiny_training_dataset(tmp_path)
    with pytest.raises(PipelineError, match="legacy or incomplete centered data"):
        validate_dataset_for_model(
            dataset, "centered-h8-h16-splat", splits=("train",)
        )


def test_training_cannot_disable_dataset_hash_verification(tmp_path: Path) -> None:
    dataset = _tiny_training_dataset(tmp_path)
    config = tmp_path / "unverified-training.json"
    config.write_text(
        json.dumps(
            {
                "training": {
                    "model_id": "mono",
                    "dataset_manifest": str(dataset),
                    "output_root": str(tmp_path / "run"),
                    "verify_hashes": False,
                    "official_initializer": {
                        "registry_id": OFFICIAL_WEIGHT_REGISTRY_ID,
                        "required": True,
                        "path": "unused.tza",
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PipelineError, match="requires verify_hashes=true"):
        train_model(config)


def test_formal_evaluation_cannot_disable_dataset_hash_verification(
    tmp_path: Path,
) -> None:
    config = tmp_path / "unverified-evaluation.json"
    config.write_text(
        json.dumps(
            {
                "evaluation": {
                    "dataset_manifest": str(tmp_path / "missing-dataset.json"),
                    "output_root": str(tmp_path / "evaluation"),
                    "require_four_grid": True,
                    "verify_hashes": False,
                    "checkpoints": [
                        {
                            "model_id": "mono",
                            "path": str(tmp_path / "missing.safetensors"),
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PipelineError, match="requires verify_hashes=true"):
        evaluate_models(config)


def test_model_override_refuses_implicit_shared_output(tmp_path: Path) -> None:
    dataset = _tiny_training_dataset(tmp_path)
    config = tmp_path / "unsafe-output.json"
    config.write_text(
        json.dumps(
            {
                "training": {
                    "model_id": "mono",
                    "dataset_manifest": str(dataset),
                    "output_root": str(tmp_path / "training" / "mono"),
                    "official_initializer": {
                        "registry_id": OFFICIAL_WEIGHT_REGISTRY_ID,
                        "required": True,
                        "path": "unused.tza",
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PipelineError, match="prevent checkpoint overwrite"):
        train_model(config, model_id="decision")


def test_resume_restores_safe_adamw_history_and_rng(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    from torch import nn
    import stereo_oidn.train as training_module

    class TinyMono(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer = nn.Conv2d(9, 3, 1)

        def forward(self, features, *, return_debug=False):
            output = self.layer(features)
            return (output, {}) if return_debug else output

    monkeypatch.setattr(
        training_module, "build_model", lambda model_id: (TinyMono(), {"tiny": True})
    )
    archive_validation = {
        "source": {"registry_id": OFFICIAL_WEIGHT_REGISTRY_ID},
        "oidn": {"version": "test"},
        "archive": {"tensor_count": 32},
    }
    initialization = {**archive_validation, "application": {"target": "mono"}}
    applications: list[str] = []
    events: list[str] = []
    verify_archives = training_module.verify_dataset_archives

    def apply_initializer(model, path):
        events.append("apply")
        applications.append(str(path))
        return initialization

    def validate_archive(path):
        events.append("initializer-preflight")
        return archive_validation

    def verify_dataset(*args, **kwargs):
        events.append("dataset-verification")
        return verify_archives(*args, **kwargs)

    monkeypatch.setattr(
        training_module, "apply_official_mono_weights", apply_initializer
    )
    monkeypatch.setattr(
        training_module,
        "validate_official_weight_archive",
        validate_archive,
    )
    monkeypatch.setattr(training_module, "verify_dataset_archives", verify_dataset)
    monkeypatch.setattr(
        training_module,
        "validate_official_initialization_record",
        lambda record, model_id=None: record,
    )
    dataset = _tiny_training_dataset(tmp_path)
    output = tmp_path / "run"
    config = tmp_path / "config.json"
    training = {
        "model_id": "mono",
        "dataset_manifest": str(dataset),
        "output_root": str(output),
        "device": "cpu",
        "epochs": 1,
        "max_steps": 1,
        "batch_size": 1,
        "workers": 0,
        "official_initializer": {
            "registry_id": OFFICIAL_WEIGHT_REGISTRY_ID,
            "required": True,
            "path": "unused.tza",
        },
        "learning_rate": 0.01,
        "cross_eye_dropout_probability": 0.0,
        "mask_erosion_radius": 0,
        "swap_training": False,
    }
    config.write_text(json.dumps({"training": training}), encoding="utf-8")
    train_model(config)
    assert applications == ["unused.tza"]
    assert events == ["initializer-preflight", "dataset-verification", "apply"]
    last = output / "last.safetensors"
    _, first_metadata = load_checkpoint(last)
    assert first_metadata["initialization"] == initialization
    state_record = first_metadata["training_state"]
    state_path = output / state_record["path"]
    tensors, state_metadata = load_training_state(state_path)
    assert state_metadata["initialization"] == initialization
    assert state_metadata["optimizer"]["type"] == "AdamW"
    assert any(name.endswith("exp_avg") for name in tensors)

    events_after_fresh = list(events)
    with pytest.raises(PipelineError, match="start_epoch"):
        train_model(config, resume=last)
    assert applications == ["unused.tza"]
    assert events == events_after_fresh
    assert events.count("initializer-preflight") == 1

    with pytest.raises(PipelineError, match="cannot be used when resuming"):
        train_model(config, resume=last, initial_weights="another.tza")

    training["epochs"] = 2
    config.write_text(json.dumps({"training": training}), encoding="utf-8")
    train_model(config, resume=last)
    assert applications == ["unused.tza"]
    _, resumed_metadata = load_checkpoint(last)
    assert resumed_metadata["epoch"] == 1
    assert [entry["epoch"] for entry in resumed_metadata["history"]] == [0, 1]
    assert resumed_metadata["best_validation_total"] <= first_metadata["best_validation_total"]

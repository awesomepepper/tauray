"""Camera, augmentation, and checkpoint regression tests for the EpiNAF pilot."""

from collections import Counter
from dataclasses import fields, replace
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from stereo_oidn.epinaf_model import EpiNAFConfig, NAFBlock, build_epinaf_model
from stereo_oidn.epinaf_pilot import PRIMARY_VARIANTS, evaluate_pilot_checkpoint, pilot_loss, train_pilot_run
from stereo_oidn.epinaf_pilot_data import (
    EpiNAFPilotDataset, PilotSampleRecord, hable_srgb, load_pilot_samples,
    mask_cross_eye_dropout, oidn_autoexposure, pair_autoexposure, select_stratified_pairs,
)
from stereo_oidn.epipolar_geometry import (
    build_epipolar_geometry, crop_projection_matrix, crop_stereo_cameras, estimate_crop_disparity,
)
from stereo_oidn.losses import pu_decode, pu_encode


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _rig(*, turned=False):
    projection = torch.tensor([
        [1.2, 0.0, 0.09, 0.0],
        [0.0, 1.4, -0.05, 0.0],
        [0.0, 0.0, -1.001, -0.05],
        [0.0, 0.0, -1.0, 0.0],
    ]).repeat(2, 1, 1)
    pose = torch.eye(4).repeat(2, 1, 1)
    pose[:, 0, 3] = torch.tensor((-0.075, 0.075))
    if turned:
        for eye, yaw in enumerate((0.15, 0.23)):
            c, s = math.cos(yaw), math.sin(yaw)
            pose[eye, :3, :3] = torch.tensor(((c, 0, s), (0, 1, 0), (-s, 0, c)))
        projection[1, 0, 2] -= 0.035
        pose[1, 1, 3] = 0.018
    return projection, torch.linalg.inv(projection), pose


def _slanted_plane(h, w, ip, pose):
    x = (torch.arange(w, dtype=torch.float64) + 0.5) * 2 / w - 1
    y = 1 - (torch.arange(h, dtype=torch.float64) + 0.5) * 2 / h
    y, x = torch.meshgrid(y, x, indexing="ij")
    clip = torch.stack((x, y, torch.zeros_like(x), torch.ones_like(x)))
    view_ray = (ip.double() @ clip.flatten(1))[:, :3]
    view_ray /= -view_ray[:, 2:3].clone()
    world_ray = pose[:, :3, :3].double() @ view_ray
    normal = torch.tensor((0.08, -0.17, 1.0), dtype=torch.float64)
    depth = (-2.3 - pose[:, :3, 3].double() @ normal)[:, None] / (normal @ world_ray)
    return depth.reshape(1, 2, 1, h, w).float()


def _pixel_coords(grid, h, w):
    return (grid + 1) * grid.new_tensor((w / 2, h / 2)) - 0.5


@pytest.mark.parametrize("left_right", [(29, 29), (29, 35)])
def test_crop_projection_exact_on_turned_rig(left_right):
    h, w = 112, 128
    p, ip, pose = _rig(turned=True)
    depth = _slanted_plane(h, w, ip, pose)
    boxes = tuple((17, left, 64, 64) for left in left_right)
    p0, ip0 = crop_projection_matrix(p, ip, (h, w), boxes[0])
    torch.testing.assert_close(p0 @ ip0, torch.eye(4).expand_as(p), atol=2e-5, rtol=0)
    assert torch.equal(p0[:, 3], p[:, 3])
    cropped_ip = crop_stereo_cameras(ip[None], (h, w), boxes)
    cropped_p = torch.linalg.inv(cropped_ip)
    torch.testing.assert_close(cropped_p[0, :, 3], p[:, 3], atol=1e-7, rtol=0)
    patch = torch.stack([depth[:, eye, :, y:y + ch, x:x + cw] for eye, (y, x, ch, cw) in enumerate(boxes)], dim=1)
    full = build_epipolar_geometry(depth, ip[None], pose[None], scales=(1,)).levels[1]
    crop = build_epipolar_geometry(patch, cropped_ip, pose[None], scales=(1,)).levels[1]
    for eye, (top, left, ch, cw) in enumerate(boxes):
        other_y, other_x, _, _ = boxes[1 - eye]
        full_grid = full.grid[0, eye, top:top + ch, left:left + cw]
        valid = crop.valid[0, eye, 0].bool()
        assert valid.sum() > 3300
        full_xy = _pixel_coords(full_grid.double(), h, w) - full_grid.new_tensor((other_x, other_y))
        cropped_xy = _pixel_coords(crop.grid[0, eye].double(), ch, cw)
        assert (full_xy[valid] - cropped_xy[valid]).abs().max() < 2e-5


def test_crop_disparity_matches_rectified_plane_and_falls_back():
    p, ip, pose = _rig()
    h, w, z = 64, 96, 2.0
    depth = torch.full((2, 1, h, w), z)
    box = (8, 16, 48, 64)
    expected = p[0, 0, 0].item() * 0.15 * w / (2 * z)
    assert estimate_crop_disparity(depth, ip, pose, box) == pytest.approx(-expected, abs=2e-5)
    assert estimate_crop_disparity(depth, ip, pose, box, anchor_eye=1) == pytest.approx(expected, abs=2e-5)
    assert estimate_crop_disparity(depth, ip, pose, (8, 16, 16, 16)) == 0.0
    with pytest.raises(ValueError, match="crop"):
        crop_projection_matrix(p, ip, (h, w), (0, 0, 17, 16))


@pytest.mark.parametrize("window", [(4, 6), (3, 5), (20, 4)])
def test_tlc_exact_centered_average(window):
    value = torch.randn(2, 3, 7, 9, generator=torch.Generator().manual_seed(123))
    block = NAFBlock(3)
    block.tlc_window = window
    output = block._channel_pool(value)

    def weights(length, size):
        position = torch.arange(length)
        # Exact overlap between each pixel's unit interval and the centered box.
        return ((min(size, length) + 1) / 2 - (position[:, None] - position).abs()).clamp(0, 1)

    height = weights(value.shape[-2], window[0])
    width = weights(value.shape[-1], window[1])
    reference = torch.einsum("ij,bcjk,lk->bcil", height, value, width)
    reference /= height.sum(1)[:, None] * width.sum(1)
    torch.testing.assert_close(output, reference, atol=4e-7, rtol=1e-6)
    torch.testing.assert_close(output, block._channel_pool(value.flip((-1, -2))).flip((-1, -2)), atol=4e-7, rtol=1e-6)


def test_model_tlc_config_toggle_and_eye_swap():
    model = build_epinaf_model("fast", seed=723, use_residual=False).eval()
    rng = torch.Generator().manual_seed(53)
    h, w = 64, 96
    value = torch.rand((1, 2, 9, h, w), generator=rng)
    _, ip, pose = _rig(turned=True)
    geometry = build_epipolar_geometry(_slanted_plane(h, w, ip, pose), ip[None], pose[None])
    with torch.inference_mode():
        for module in model.modules():
            if isinstance(module, NAFBlock):
                module.beta.fill_(1.0)
        baseline = model(value, geometry)
        model.set_tlc_patch_size((h, w))
        torch.testing.assert_close(model(value, geometry), baseline, atol=0, rtol=0)
        model.set_tlc_patch_size((32, 32))
        assert {block.scale: block.tlc_window for block in model.modules() if isinstance(block, NAFBlock)} == {
            2: (16, 16), 4: (8, 8), 8: (4, 4), 16: (2, 2),
        }
        local = model(value, geometry)
        assert (local - baseline).abs().max() > 1e-6
        torch.testing.assert_close(model(value.flip(1), geometry.swapped()).flip(1), local, atol=1e-7, rtol=0)
        assert EpiNAFConfig.from_config_dict(json.loads(json.dumps(model.config.config_to_dict()))) == model.config


def test_exposure_and_display_match_reference_math():
    rgb = np.ones((19, 17, 3), dtype=np.float32)
    rgb[9:, 8:, 0] = 7
    rgb[:9, :8] = 0
    rgb[0, 9] = np.nan
    luminance = rgb @ np.array((0.2126, 0.7152, 0.0722), dtype=np.float32)
    luminance_bins = [
        np.nanmean(luminance[top:bottom, left:right])
        for top, bottom in ((0, 9), (9, 19)) for left, right in ((0, 8), (8, 17))
    ]
    expected = 0.18 / math.exp(np.mean([math.log(value) for value in luminance_bins if value > 0]))
    assert oidn_autoexposure(rgb) == pytest.approx(expected)
    assert oidn_autoexposure(np.zeros_like(rgb)) == 1.0
    exposure, eyes = pair_autoexposure(np.stack((rgb, 4 * rgb)))
    assert eyes == pytest.approx((expected, expected / 4))
    assert exposure == pytest.approx(expected / 2)
    hdr = torch.tensor((float("nan"), 0, 0.003, 0.18, 1.0, 1000.0), requires_grad=True)
    srgb = hable_srgb(hdr)
    assert srgb[0] == srgb[1] == 0 and srgb[-1].item() == pytest.approx(1)
    assert srgb[3].item() == pytest.approx(0.46136, abs=2e-5)
    srgb.sum().backward()
    assert torch.isfinite(hdr.grad).all()


def _cam_dict(p, ip, pose):
    return {
        eye: {
            name: matrix[index].T.flatten().tolist()
            for name, matrix in zip(("projection", "inverse_projection", "inverse_view"), (p, ip, pose))
        }
        for index, eye in enumerate(("left", "right"))
    }


@pytest.fixture
def synthetic_manifest(tmp_path):
    p, ip, pose = _rig()
    cameras = _cam_dict(p, ip, pose)
    h, w = 64, 80
    rows = []
    aov = np.broadcast_to(np.array((0.1, 0.3, 0.7), dtype=np.float32)[None, :, None, None], (2, 3, h, w)).copy()
    vectors = np.broadcast_to(np.array(((0.0, 0.6, 0.8), (0.8, 0.0, 0.6)), dtype=np.float32)[:, :, None, None], aov.shape)
    for index, scene in enumerate((*[f"scene-{i}" for i in range(6)], "kitchen")):
        rng = np.random.default_rng(index + 25)
        target = rng.random(aov.shape, dtype=np.float32) * aov + 0.01
        noisy = target * 1.5
        np.savez(tmp_path / f"{scene}-sample.npz", color=noisy, albedo=aov, normal=vectors)
        np.savez(tmp_path / f"{scene}-static.npz", target=target)
        np.savez(
            tmp_path / f"{scene}-geometry.npz", depth=np.full((2, 1, h, w), 1.0, np.float32),
            projection=p.numpy(), inverse_projection=ip.numpy(), inverse_view=pose.numpy(),
        )
        rows.append({
            "id": f"{scene}-0", "scene": scene, "seed": 0, "pose_id": "p00", "reuse": "on",
            "capture_scene": f"{scene}-p00", "source_frame": 3,
            "sample_archive": {"path": f"{scene}-sample.npz"},
            "static_archive": {"path": f"{scene}-static.npz"},
            "geometry_archive": {"path": f"{scene}-geometry.npz"},
            "cameras": cameras,
        })
    manifest = tmp_path / "dataset_manifest.json"
    manifest.write_text(json.dumps({"samples": rows}), encoding="utf-8")
    return manifest


def test_camera_sources_are_resolved_in_order(synthetic_manifest):
    document = json.loads(synthetic_manifest.read_text())
    rows = document["samples"]
    cameras = rows[0]["cameras"]
    different = json.loads(json.dumps(cameras))
    different["right"]["inverse_view"][12] += 0.01
    for row in rows[1:4]:
        row.pop("cameras")
    synthetic_manifest.write_text(json.dumps(document), encoding="utf-8")
    capture = synthetic_manifest.with_name("capture_manifest.json")
    capture.write_text(json.dumps({"samples": [
        {"id": rows[0]["id"], "cameras": different},
        {"id": rows[1]["id"], "cameras": different},
        {"scene": rows[2]["capture_scene"], "frame": rows[2]["source_frame"], "cameras": different},
    ]}), encoding="utf-8")
    records = load_pilot_samples(synthetic_manifest)
    assert [record.cameras for record in records[:4]] == [cameras, different, different, None]
    dataset = EpiNAFPilotDataset(records, training=False, crop_size=None)
    poses = [dataset[index]["inverse_views"] for index in range(4)]
    torch.testing.assert_close(poses[0], poses[3], atol=0, rtol=0)
    torch.testing.assert_close(poses[1], poses[2], atol=0, rtol=0)
    assert poses[1][1, 0, 3] - poses[0][1, 0, 3] == pytest.approx(0.01)


def test_dataset_gain_rgb_permutation_swap_and_matches_rebuilt_geometry(synthetic_manifest):
    record = load_pilot_samples(synthetic_manifest)[0]
    h, w = 64, 80
    p, ip, pose = _rig()
    full = EpiNAFPilotDataset([record], training=False, crop_size=None)[0]
    dataset = EpiNAFPilotDataset([record], crop_size=(32, 48), gain_range=(2, 2), cross_eye_dropout_prob=1)
    observed = set()
    for epoch in range(6):
        dataset.set_epoch(epoch)
        item = dataset[0]
        assert torch.equal(item["input"], dataset[0]["input"])
        assert item["drop_cross_eye"] and item["gain"] == pytest.approx(2)
        assert item["exposure"] == pytest.approx(full["exposure"] * 2)
        assert set(item["geometry"].levels) == {1, 4, 8, 16}
        assert item["geometry"].levels[1].epipolar_dir.count_nonzero() == 0
        torch.testing.assert_close(item["inverse_views"][:, :3, :3].det(), torch.ones(2))
        swap = bool(item["inverse_views"][0, 0, 3] > 0)
        observed.add(swap)
        perm = (item["input"][0, 3:6, 0, 0, None] - full["input"][0, 3:6, 0, 0]).abs().argmin(1)
        for eye, (y, x, ch, cw) in enumerate(item["boxes"]):
            source = 1 - eye if swap else eye
            features = full["input"][source, :, y:y + ch, x:x + cw]
            torch.testing.assert_close(item["input"][eye, 3:6], features[3 + perm])
            torch.testing.assert_close(item["input"][eye, 6:], features[6:])
            torch.testing.assert_close(item["target"][eye], full["target"][source, perm, y:y + ch, x:x + cw])
            expected_pu = pu_encode(item["target"][eye] * 1.5 * item["exposure"])
            torch.testing.assert_close(item["input"][eye, :3], expected_pu, atol=1e-7, rtol=1e-6)
        normal_order_boxes = item["boxes"][::-1] if swap else item["boxes"]
        cropped_ip = crop_stereo_cameras(ip, (h, w), normal_order_boxes)
        patch = item["depth"].flip(0) if swap else item["depth"]
        expected_geo = build_epipolar_geometry(patch[None], cropped_ip, pose[None], epipolar_dir_scales=(4, 8, 16))
        if swap:
            expected_geo = expected_geo.swapped()
        for scale in expected_geo.levels:
            level = expected_geo.levels[scale]
            for field in fields(level):
                torch.testing.assert_close(getattr(item["geometry"].levels[scale], field.name), getattr(level, field.name))
    assert observed == {False, True}
    np.savez(record.static_archive, target=np.ones((2, 3, h, w), np.float32) * 100)
    after = EpiNAFPilotDataset([record], training=False, crop_size=None)[0]
    torch.testing.assert_close(after["input"], full["input"], atol=0, rtol=0)
    assert after["exposure"] == full["exposure"]


def test_full_frame_padding_preserves_pixel_lattice(synthetic_manifest):
    record = load_pilot_samples(synthetic_manifest)[0]
    for path, name in ((record.sample_archive, None), (record.geometry_archive, "depth"), (record.static_archive, "target")):
        with np.load(path) as archive:
            arrays = {key: archive[key][..., :61, :73] if name is None or key == name else archive[key] for key in archive}
        np.savez(path, **arrays)
    item = EpiNAFPilotDataset([record], training=False, crop_size=None)[0]
    assert item["input"].shape == (2, 9, 64, 80)
    assert item["image_size"] == (61, 73)
    level = item["geometry"].levels[1]
    assert not level.valid[..., 61:, :].any() and not level.valid[..., 73:].any()
    xy = _pixel_coords(level.grid[0, 0, 19, 32], 64, 80)
    expected_px = 32 - 1.2 * 0.15 * 73 / 2
    torch.testing.assert_close(xy, torch.tensor((expected_px, 19.0)), atol=1e-5, rtol=0)


def test_cross_eye_dropout_removes_only_dropped_sample_including_reflections():
    _, ip, pose = _rig()
    repeats = (2, 1, 1, 1)
    depth = torch.ones((2, 2, 1, 32, 32))
    geometry = build_epipolar_geometry(
        depth, ip.repeat(*repeats), pose.repeat(*repeats), reflection_hit_dist=depth,
    )
    masked = mask_cross_eye_dropout(geometry, torch.tensor((True, False)))
    for level in masked.levels.values():
        assert level.valid[0].count_nonzero() == level.reflection_valid[0].count_nonzero() == 0
        assert level.valid[1].count_nonzero() > 0 and level.reflection_valid[1].count_nonzero() > 0
    model = build_epinaf_model("fast", seed=73).eval()
    value = torch.rand((2, 2, 9, 32, 32), generator=torch.Generator().manual_seed(9))
    perturbed = value.clone()
    perturbed[:, 1, :3] *= 0.5
    with torch.inference_mode():
        original = model(value, masked)
        result = model(perturbed, masked)
        torch.testing.assert_close(result[0, 0], original[0, 0], atol=0, rtol=0)
        assert (result[1, 0] - original[1, 0]).abs().max() > 1e-3


def test_stratified_96_and_192_budgets_and_kitchen_exclusion():
    path = Path("unused")
    records = [
        PilotSampleRecord(f"{scene}/{pose}/{seed}", scene, str(pose), seed, path, path, path)
        for scene in (*[f"scene-{scene}" for scene in range(6)], "kitchen")
        for pose in range(16) for seed in range(2)
    ]
    records.append(replace(records[0], id="alias", capture_scene="kitchen-hmd-p00"))
    selected = select_stratified_pairs(records)
    assert len(selected) == len({(item.scene, item.pose) for item in selected}) == 96
    assert set(Counter(record.scene for record in selected).values()) == {16}
    assert selected == select_stratified_pairs(list(reversed(records)))
    all_pairs = select_stratified_pairs(records, max_pairs=192, exclude_scenes=())
    assert len(all_pairs) == 192 and all_pairs[:96] == selected
    assert set(Counter((record.scene, record.pose) for record in all_pairs).values()) == {2}
    assert all("kitchen" not in record.scene and record.id != "alias" for record in all_pairs)


def test_pilot_loss_handles_black_with_finite_gradients():
    prediction = torch.zeros((1, 2, 3, 16, 16), requires_grad=True)
    losses = pilot_loss(prediction, torch.ones_like(prediction), None, binocular_weight=0)
    losses["total"].backward()
    assert torch.isfinite(prediction.grad).all()
    assert losses["total"] > losses["reconstruction"] > 0
    torch.testing.assert_close(pu_decode(pu_encode(torch.zeros(1))), torch.zeros(1))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable",
))])
def test_synthetic_pilot_train_resume_and_evaluate(synthetic_manifest, tmp_path, device):
    samples = load_pilot_samples(synthetic_manifest)
    train_outputs = {}
    cohorts = dict(kitchen=samples, oldnoise=[samples[0]], newnoise=[samples[1]], newpose=[samples[2]])
    for variant in PRIMARY_VARIANTS:
        output_dir = tmp_path / device / variant
        common = dict(variant=variant, crop_size=(32, 32), batch_size=2, grad_accum=2, device=device)
        if variant == "fast-stereo-nores":
            partial = train_pilot_run(samples, output_dir, epochs=2, stop_after_epoch=1, **common)
            assert Path(partial["checkpoint"]).name == "latest.training.pth"
            assert not (output_dir / "final.pth").exists()
            trained = train_pilot_run(samples, output_dir, epochs=2, resume=True, **common)
            if device == "cpu":
                uninterrupted = train_pilot_run(samples, tmp_path / "uninterrupted", epochs=2, **common)
                first, second = (torch.load(run["checkpoint"], weights_only=True) for run in (trained, uninterrupted))
                assert first["model_sha256"] == second["model_sha256"]
                assert trained["history"] == uninterrupted["history"]
        else:
            trained = train_pilot_run(samples, output_dir, epochs=1, **common)
        train_outputs[variant] = trained["checkpoint"]
        assert len(trained["sample_ids"]) == 6 and "kitchen-0" not in trained["sample_ids"]
        state = torch.load(trained["checkpoint"], map_location="cpu", weights_only=True)
        cfg = EpiNAFConfig.from_config_dict(state["model_config"])
        assert cfg.config_to_dict() == state["model_config"]
        assert cfg.preset == "fast" and cfg.tlc_patch_size == (32, 32)
        assert cfg.use_residual == (variant == "fast-stereo-res005")
        if cfg.use_residual:
            assert cfg.residual_bound == 0.05
        assert state["scheduler"]["last_epoch"] == 2 * trained["epoch"]
        assert bool(state["scaler"]) == (device == "cuda")
        assert len(state["model_sha256"]) == 64
        assert all(row["optimizer_updates"] == 2 for row in trained["history"])
        report = evaluate_pilot_checkpoint(
            trained["checkpoint"], cohorts, device=device, compare_no_tlc=True, report_path=output_dir / "metrics.json",
        )
        assert json.loads((output_dir / "metrics.json").read_text())["tlc_patch_size"] == [32, 32]
        assert set(report["cohorts"]) == set(cohorts)
        for cohort in report["cohorts"].values():
            assert "no_tlc" in cohort
            assert all(math.isfinite(metric) for metric in cohort["primary"].values())
        kitchen = report["cohorts"]["kitchen"]
        if variant == "fast-mono-nores":
            assert state["pilot_config"]["binocular_weight"] == 0 and "causal_delta" not in kitchen
        else:
            assert state["pilot_config"]["binocular_weight"] == 0.05
            assert kitchen["causal_delta"]["delta_psnr"] == pytest.approx(
                kitchen["primary"]["srgb_psnr"] - kitchen["causal_target_only"]["srgb_psnr"]
            )
            assert kitchen["primary"]["stereo_valid_fraction"] > 0.75
    if device == "cpu":
        _check_cli_report(train_outputs, synthetic_manifest, tmp_path)


def _check_cli_report(train_outputs, manifest, tmp_path):
    cli = Path(__file__).resolve().parents[3] / "tools" / "run_epinaf_pilot.py"
    output = tmp_path / "cli"
    command = [sys.executable, str(cli), "--device", "cpu", "--compare-no-tlc",
               "--kitchen-manifest", str(manifest), "--output-dir", str(output)]
    for checkpoint in train_outputs.values():
        command.extend(("--checkpoint", checkpoint))
    encoding = {**os.environ, "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    run = subprocess.run(command, env=encoding, capture_output=True, encoding="utf-8", check=True, timeout=120)
    markdown = (output / "comparison.md").read_text(encoding="utf-8")
    assert run.stdout == markdown and "[causal target-only]" in markdown
    assert all(f"| {variant} | 1 |" in markdown for variant in PRIMARY_VARIANTS)
    report = json.loads((output / "report.json").read_text())
    assert set(report["evaluation"]) == set(PRIMARY_VARIANTS)
    assert len(report["external_references"]) == 6
    for archive in report["external_references"]:
        assert archive["initialization"] == "OIDN 2.5.1 pretrained"
        assert archive["reuse"] in ("reuse-on", "reuse-off")


def test_cross_eye_dropout_preserves_binocular_supervision(synthetic_manifest, tmp_path):
    samples = load_pilot_samples(synthetic_manifest)
    trained = train_pilot_run(
        samples, tmp_path / "drop100", variant="fast-stereo-nores", epochs=1, steps_per_epoch=1,
        batch_size=2, crop_size=(32, 32), cross_eye_dropout=1.0, binocular_weight=0.05, device="cpu",
    )
    assert trained["history"][0]["binocular"] > 0.0


def test_cli_eval_falls_back_to_capture_manifest_when_eval_capture_omitted(synthetic_manifest, tmp_path):
    document = json.loads(synthetic_manifest.read_text(encoding="utf-8"))
    capture_rows = []
    kitchen_rows = []
    for row in document["samples"]:
        cameras = row.pop("cameras")
        capture_rows.append({"id": row["id"], "cameras": cameras})
        if row["scene"] == "kitchen":
            # Strip cameras from geometry archive so only --capture-manifest supplies them.
            geo_path = synthetic_manifest.parent / row["geometry_archive"]["path"]
            with np.load(geo_path) as archive:
                depth = archive["depth"].copy()
            stripped = tmp_path / "kitchen-depth-only.npz"
            np.savez(stripped, depth=depth)
            kitchen_row = json.loads(json.dumps(row))
            kitchen_row["sample_archive"] = {"path": str((synthetic_manifest.parent / row["sample_archive"]["path"]).resolve())}
            kitchen_row["static_archive"] = {"path": str((synthetic_manifest.parent / row["static_archive"]["path"]).resolve())}
            kitchen_row["geometry_archive"] = {"path": str(stripped.resolve())}
            kitchen_rows.append(kitchen_row)
    capture_path = tmp_path / "shared_capture.json"
    capture_path.write_text(json.dumps({"samples": capture_rows}), encoding="utf-8")
    eval_dir = tmp_path / "separate_eval"
    eval_dir.mkdir()
    kitchen_manifest = eval_dir / "kitchen.json"
    kitchen_manifest.write_text(json.dumps({"samples": kitchen_rows}), encoding="utf-8")
    train_manifest = tmp_path / "train.json"
    train_manifest.write_text(json.dumps(document), encoding="utf-8")

    cli = Path(__file__).resolve().parents[3] / "tools" / "run_epinaf_pilot.py"
    output = tmp_path / "cli_fallback"
    command = [
        sys.executable, str(cli), "--device", "cpu", "--variant", "fast-stereo-nores",
        "--train-manifest", str(train_manifest), "--kitchen-manifest", str(kitchen_manifest),
        "--capture-manifest", str(capture_path), "--epochs", "1", "--steps-per-epoch", "1",
        "--crop-size", "32", "--output-dir", str(output),
    ]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    subprocess.run(command, env=env, capture_output=True, encoding="utf-8", check=True, timeout=120)
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["evaluation"]["fast-stereo-nores"]["cohorts"]["kitchen"]["primary"]["pairs"] == 1


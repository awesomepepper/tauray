from dataclasses import fields, replace
import math

import pytest
import torch
import torch.nn.functional as F

from stereo_oidn.affinity_head import StereoAffinityKernelHead
from stereo_oidn.epinaf_model import MODEL_ID, build_epinaf_model
from stereo_oidn.epipolar_attention import GeometryGuidedEpipolarAttention
from stereo_oidn.epipolar_geometry import (
    build_epipolar_geometry,
    epipolar_geometry_from_capture,
    epipolar_geometry_from_ndc_capture,
)
from stereo_oidn.losses import pu_decode, pu_reconstruction_loss, residual_binocular_consistency_loss


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    count = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(count)


def cameras(device="cpu", *, baseline=.07, turned=False):
    near, far = .1, 20
    projection = torch.tensor([
        [1., 0., 0., 0.], [0., 1.2, 0., 0.],
        [0., 0., -far / (far - near), -far * near / (far - near)], [0., 0., -1., 0.],
    ], device=device).repeat(1, 2, 1, 1)
    poses = torch.eye(4, device=device).repeat(1, 2, 1, 1)
    poses[0, 1, 0, 3] = baseline
    if turned:
        a = .14
        poses[0, 1, :3, :3] = torch.tensor([
            [math.cos(a), 0., math.sin(a)], [0., 1., 0.], [-math.sin(a), 0., math.cos(a)],
        ], device=device)
        poses[0, 1, 1:3, 3] = torch.tensor((.06, .03), device=device)
        projection[0, 1, 0, 2] = .05
        projection[0, 1, 1, 2] = -.03
    inverse = torch.linalg.inv(projection)
    records = {
        eye: {
            name: matrix[0, index].T.flatten().tolist()
            for name, matrix in (("projection", projection), ("inverse_projection", inverse), ("inverse_view", poses))
        }
        for index, eye in enumerate(("left", "right"))
    }
    return projection, inverse, poses, records


def geometry(h=32, w=48, device="cpu", reflection=False, *, baseline=.07, batch=1):
    _, inverse, poses, _ = cameras(device, baseline=baseline)
    depth = torch.full((batch, 2, 1, h, w), 2., device=device)
    return build_epipolar_geometry(
        depth, inverse.expand(batch, -1, -1, -1), poses.expand(batch, -1, -1, -1),
        reflection_hit_dist=torch.full_like(depth, 3.) if reflection else None,
    )


def masked(geo):
    return replace(geo, levels={
        scale: replace(
            level,
            valid=torch.zeros_like(level.valid),
            reflection_valid=None if level.reflection_valid is None else torch.zeros_like(level.reflection_valid),
        )
        for scale, level in geo.levels.items()
    })


def little_model(**overrides):
    values = dict(widths=(8, 12, 16, 24), hidden_channels=12, embed_dim=4, window_radius=1)
    return build_epinaf_model(seed=83, **(values | overrides))


def activate(module):
    generator = torch.Generator().manual_seed(990)
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if name.endswith(("beta", "gamma")):
                parameter.uniform_(-.4, .4, generator=generator)
        for submodule in module.modules():
            if isinstance(submodule, StereoAffinityKernelHead) and submodule.use_residual:
                submodule.predict_out.weight[-12:].normal_(std=.08, generator=generator)
                submodule.predict_out.bias[-12:].normal_(std=.08, generator=generator)


def project_point(projection, ip, poses, eye, xy, depth, *, ray_distance=0.0):
    pixel = torch.tensor((*xy, 0., 1.), dtype=torch.float64)
    ray = ip[0, eye].double() @ pixel
    ray_unit_z = ray[:3] / -ray[2]
    unit_ray = ray_unit_z / ray_unit_z.norm()
    point3 = ray_unit_z * depth + unit_ray * ray_distance
    point = torch.cat((point3, ray.new_ones(1)))
    other_view = torch.linalg.solve(poses[0, 1 - eye].double(), poses[0, eye].double() @ point)
    clip = projection[0, 1 - eye].double() @ other_view
    return clip[:2] / clip[3] * clip.new_tensor((1, -1)), -other_view[2]


@pytest.mark.parametrize("turned", (False, True))
def test_analytic_projection_tangent_and_reflection(turned):
    h, w = 32, 48
    projection, ip, poses, records = cameras(turned=turned)
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    # A slanted 3D plane has reciprocal depth affine in image coordinates.
    depths = torch.stack((torch.full_like(xx, 2., dtype=torch.float32), (.65 - .003 * xx - .002 * yy).reciprocal()))
    depth = depths[None, :, None]
    dist = torch.full_like(depth, 1.4)
    geo = build_epipolar_geometry(depth, ip, poses, reflection_hit_dist=dist)
    swapped = build_epipolar_geometry(depth.flip(1), ip.flip(1), poses.flip(1), reflection_hit_dist=dist.flip(1))
    from_capture = epipolar_geometry_from_capture(depth, records, reflection_hit_dist=dist)
    for scale, level in geo.levels.items():
        sh, sw = h // scale, w // scale
        for field in fields(level):
            tensor = getattr(level, field.name)
            assert tensor.dtype == torch.float32
            torch.testing.assert_close(tensor, getattr(swapped.swapped().levels[scale], field.name), rtol=0, atol=0)
            torch.testing.assert_close(tensor, getattr(from_capture.to("cpu").levels[scale], field.name), rtol=0, atol=0)
        for eye in (0, 1):
            # Test an off-axis pixel so ray_distance * (-unit_ray.z) differs from raw +ray_distance.
            y, x = max(0, sh // 4), max(0, sw // 4)
            xy = ((x + .5) * 2 / sw - 1, 1 - (y + .5) * 2 / sh)
            nearest_depth = depths[eye, y * scale + scale // 2, x * scale + scale // 2].item()
            assert level.target_depth[0, eye, 0, y, x].item() == nearest_depth
            expected, z = project_point(projection, ip, poses, eye, xy, nearest_depth)
            deeper, _ = project_point(projection, ip, poses, eye, xy, nearest_depth * 1.001)
            reflected, _ = project_point(projection, ip, poses, eye, xy, nearest_depth, ray_distance=1.4)
            step = level.epipolar_dir[0, eye, y, x].double()
            resolution = step.new_tensor((sw / 2, sh / 2))
            finite_difference = (deeper - expected) * resolution
            torch.testing.assert_close(step * resolution, finite_difference / finite_difference.norm(), atol=2e-6, rtol=0)
            torch.testing.assert_close(level.grid[0, eye, y, x].double(), expected, atol=2e-6, rtol=0)
            torch.testing.assert_close(level.predicted_other_depth[0, eye, 0, y, x].double(), z, atol=2e-6, rtol=0)
            torch.testing.assert_close(level.reflection_grid[0, eye, y, x].double(), reflected, atol=2e-6, rtol=0)
            assert level.valid[0, eye, 0, y, x] == level.reflection_valid[0, eye, 0, y, x] == 1


def test_ndc_sky_bounds_and_zero_baseline():
    projection, ip, poses, records = cameras(baseline=0.)
    depth = torch.full((1, 2, 1, 16, 32), 2.)
    ndc = -projection[0, 0, 2, 2] + projection[0, 0, 2, 3] / depth
    ndc[0, 0, 0, 0, :5] = torch.tensor((1., float("nan"), -.1, 1.01, float("inf")))
    dist = torch.ones_like(depth)
    dist[0, 0, 0, 1, :2] = torch.tensor((0., float("nan")))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        level = epipolar_geometry_from_ndc_capture(ndc, records, reflection_hit_dist=dist).levels[1]
    assert not level.valid[0, 0, 0, 0, :5].any()
    assert (level.grid[0, 0, 0, :5] == 2).all()
    assert not level.other_surface_valid[0, 1, 0, 0, :5].any()
    assert not level.reflection_valid[0, 0, 0, 1, :2].any()
    assert level.valid[0, 1, 0, 0, 0] == 1  # projection validity ignores source surface
    torch.testing.assert_close(level.target_depth[..., 2:, :], depth[..., 2:, :], atol=1e-5, rtol=0)
    # Zero-baseline cameras produce a degenerate (zero) epipolar derivative.
    torch.testing.assert_close(level.epipolar_dir[0, 1], torch.zeros(16, 32, 2), rtol=0, atol=0)
    with pytest.raises(ValueError, match="divisible|multiples"):
        build_epipolar_geometry(depth[..., :15, :], ip, poses)
    bad_pose = poses.clone()
    bad_pose[0, 0, 0, 0] = 2.
    with pytest.raises(ValueError, match="rigid"):
        build_epipolar_geometry(depth, ip, bad_pose)
    with pytest.raises(ValueError, match="perspective"):
        build_epipolar_geometry(depth, poses, poses)
    with pytest.raises(ValueError, match="finite"):
        build_epipolar_geometry(depth, ip * float("nan"), poses)


def test_offscreen_surface_is_still_a_source_and_invalid_depth_is_zeroed():
    _, ip, poses, _ = cameras(baseline=.5)
    depth = torch.full((1, 2, 1, 16, 32), 2.)
    depth[:, 0, :, 0, 12:14] = torch.tensor((.02, 25.))
    valid = torch.ones_like(depth)
    valid[:, 1, :, 1, 16] = 0
    level = build_epipolar_geometry(depth, ip, poses, surface_valid=valid).levels[1]
    assert level.valid[0, 0, 0, 0, 0] == 0  # offscreen in the right eye
    assert level.other_surface_valid[0, 1, 0, 0, 0] == 1
    assert level.other_depth[0, 1, 0, 0, 0] == 2
    assert (level.predicted_other_depth[0, 0, 0, 0, 12:14] == 0).all()
    assert (level.grid[0, 0, 0, 12:14] == 2).all()
    assert level.target_depth[0, 1, 0, 1, 16] == 0
    assert level.predicted_other_depth[0, 1, 0, 1, 16] == 0
    moved = poses.clone()
    moved[0, 1, 2, 3] = -3  # points with depth 2 lie behind the right eye
    assert not build_epipolar_geometry(depth, ip, moved).levels[1].valid[0, 0, 0, 2:, :].any()


def test_attention_identity_swap_isolation_and_causality():
    rng = torch.Generator().manual_seed(12)
    feat = torch.rand(2, 2, 8, 8, 12, generator=rng)
    normals = torch.rand(2, 2, 3, 8, 12, generator=rng) * 2 - 1
    geo = geometry(batch=2, reflection=True)
    level = geo.levels[4]
    attention = GeometryGuidedEpipolarAttention(8)
    assert torch.equal(feat, attention(feat, level, normals=normals))
    activate(attention)
    result, debug = attention(feat, level, normals=normals, return_debug=True)
    assert debug["weights"].shape == (2, 2, 4, 7, 8, 12)
    assert debug["cross_valid"][:, :, -1].any()
    assert (debug["weights"][:, :, :, 1:] * ~debug["cross_valid"].unsqueeze(2)).count_nonzero() == 0
    torch.testing.assert_close(
        result.flip(1), attention(feat.flip(1), geo.swapped().levels[4], normals=normals.flip(1)), rtol=0, atol=0,
    )
    different = feat.clone()
    different[:, 1] = different[:, 1].flip(-1)
    assert (attention(different, level, normals=normals)[:, 0] - result[:, 0]).abs().max() > 1e-4
    invalid = masked(geo).levels[4]
    baseline = attention(feat, invalid)[:, 0]
    assert torch.equal(baseline, attention(feat, None, cross_eye_mode="target-only")[:, 0])
    assert torch.equal(baseline, attention(different, invalid)[:, 0])
    different[:, 1, :, ::2] = float("nan")
    different[:, 1, :, 1::2] = float("inf")
    assert torch.equal(baseline, attention(different, invalid)[:, 0])
    assert torch.equal(baseline, attention(different, level, normals=normals)[:, 0])
    corrupted = different.detach().requires_grad_()
    attention(corrupted, level, normals=normals)[:, 0].mean().backward()
    assert torch.isfinite(corrupted.grad).all()
    assert torch.count_nonzero(corrupted.grad[:, 1]) == 0


def test_head_active_swap_causality_occlusion_and_nan_isolation():
    rng = torch.Generator().manual_seed(55)
    raw = torch.rand(1, 2, 9, 32, 48, generator=rng)
    features = torch.rand(1, 2, 8, 16, 24, generator=rng)
    geo = geometry()
    level = geo.levels[1]
    head = StereoAffinityKernelHead(8)
    assert torch.count_nonzero(head.predict_out.weight[-12:]) == 0
    assert torch.count_nonzero(head.predict_out.bias[-12:]) == 0
    activate(head)
    result = head(features, raw, level)
    torch.testing.assert_close(result.flip(1), head(features.flip(1), raw.flip(1), geo.swapped().levels[1]), rtol=0, atol=0)
    different = raw.clone()
    different[:, 1, :3] += .3
    assert (head(features, different, level)[:, 0] - result[:, 0]).abs().max() > 1e-3
    baseline = head(features, raw, level, cross_eye_mode="target-only")[:, 0]
    assert torch.equal(baseline, head(features, different, level, cross_eye_mode="target-only")[:, 0])
    assert torch.equal(baseline, head(features, different, masked(geo).levels[1])[:, 0])
    occluded = replace(level, other_depth=level.other_depth * .5)
    assert torch.equal(baseline, head(features, different, occluded)[:, 0])
    different[:, 1, :, ::2] = float("inf")
    different[:, 1, :, 1::2] = float("nan")
    features[:, 1] = float("nan")
    assert torch.equal(baseline, head(features, different, level)[:, 0])


def test_convex_hull_and_exact_constant_border_colors():
    rng = torch.Generator().manual_seed(30)
    raw = torch.rand(1, 2, 9, 32, 48, generator=rng)
    features = torch.rand(1, 2, 8, 16, 24, generator=rng)
    head = StereoAffinityKernelHead(8, use_residual=False)
    level = geometry(baseline=0.).levels[1]
    # At zero disparity both eyes' entire receptive field is a common 7x7 region.
    rgb = raw[:, :, :3].flatten(0, 1)
    for mode in ("stereo", "target-only"):
        result = head(features, raw, level, cross_eye_mode=mode).flatten(0, 1)
        upper = F.max_pool2d(rgb, 7, stride=1, padding=3)
        lower = -F.max_pool2d(-rgb, 7, stride=1, padding=3)
        if mode == "stereo":
            upper = torch.maximum(upper, upper.flip(0))
            lower = torch.minimum(lower, lower.flip(0))
        assert ((result >= lower) & (result <= upper)).all()
    raw[:, :, :3] = torch.tensor((.19, .67, .83)).view(1, 1, 3, 1, 1)
    # Fractional disparity and edge interpolation exercise exact constant preservation.
    assert torch.equal(head(features, raw, geometry().levels[1]), raw[:, :, :3])
    with torch.no_grad():
        head.self_bias.fill_(-200)
        head.cross_bias.fill_(200)
    assert torch.equal(head(features, raw, geometry().levels[1]), raw[:, :, :3])


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_model_active_swap_direction_of_influence_and_contract(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for FP16 swap test")
    model = little_model()
    activate(model)
    model.to(device)
    raw = torch.rand(1, 2, 9, 32, 48, generator=torch.Generator().manual_seed(88)).to(device)
    geo = geometry(device=device, reflection=True)
    with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        result, debug = model(raw, geo, return_debug=True)
        assert set(debug["encoder_attention"]) == {4, 8, 16}
        assert set(debug["decoder_attention"]) == {4}
        assert torch.equal(model(raw.flip(1), geo.swapped()), result.flip(1))
        different = raw.clone()
        different[:, 1, :3] += .2
        assert (model(different, geo)[:, 0] - result[:, 0]).abs().max() > 1e-3
        baseline = model(raw, cross_eye_mode="target-only")[:, 0]
        corrupt = different.clone()
        corrupt[:, 1] = float("nan")
        for other in (different, corrupt):
            assert torch.equal(baseline, model(other, geo, cross_eye_mode="target-only")[:, 0])
            assert torch.equal(baseline, model(other, masked(geo))[:, 0])
        with pytest.raises(ValueError, match="requires epipolar"):
            model(raw)
        with pytest.raises(ValueError, match="missing scale 16"):
            model(raw, replace(geo, levels={s: level for s, level in geo.levels.items() if s != 16}))
        with pytest.raises(ValueError, match="cross_eye_mode"):
            model(raw, geo, cross_eye_mode="mono")
        with pytest.raises(ValueError, match="multiples"):
            model(raw[..., :-1], geo)
    assert model.model_id == MODEL_ID


@pytest.mark.parametrize("amp", (False, True), ids=("cpu-fp32", "cuda-fp16"))
def test_adam_all_gradients_strict_state_dict_and_checkpointing(amp):
    if amp and not torch.cuda.is_available():
        pytest.skip("CUDA required for FP16 AMP")
    device = "cuda" if amp else "cpu"
    model = little_model().to(device)
    checkpointed = little_model(activation_checkpointing=True).to(device)
    checkpointed.load_state_dict(model.state_dict(), strict=True)
    value = torch.rand(1, 2, 9, 32, 48, device=device)
    with torch.autocast(device, dtype=torch.float16, enabled=amp):
        geo = geometry(device=device, reflection=True)
    assert geo.levels[1].grid.dtype == torch.float32
    for module in (model, checkpointed):
        optimizer = torch.optim.Adam(module.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler(device, init_scale=128., enabled=amp)
        before = module.affinity_head.predict_out.weight.detach().clone()
        with torch.autocast(device, dtype=torch.float16, enabled=amp):
            output = module(value, geo)
        assert output.shape == (1, 2, 3, 32, 48) and torch.isfinite(output).all()
        scaler.scale(output.square().mean()).backward()
        scaler.unscale_(optimizer)
        for name, parameter in module.named_parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        scaler.step(optimizer)
        scaler.update()
        assert not torch.equal(module.affinity_head.predict_out.weight, before)
        if module is model:
            prior = output.detach()
        else:
            torch.testing.assert_close(output, prior, rtol=0, atol=0)
    for p, q in zip(model.parameters(), checkpointed.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, atol=5e-6, rtol=1e-4)
        torch.testing.assert_close(p, q, atol=5e-6, rtol=1e-4)
    restored = little_model().to(device)
    restored.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=amp):
        assert torch.equal(restored(value, geo), model(value, geo))


def test_synthetic_stereo_training_beats_matched_target_only():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = torch.Generator(device=device).manual_seed(1208)
    h, w = 32, 48
    _, ip, poses, _ = cameras(device, baseline=4 / w)
    depth = torch.full((1, 2, 1, h, w), 2., device=device)
    depth[:, 1, :, :, 17:22] = .8
    geo = build_epipolar_geometry(depth, ip, poses)
    # Realistic indoor linear HDR radiance in [0.05, 0.8] so PU and linear-HDR
    # binocular consistency losses operate at production scale.
    clean_left = .20 + torch.rand(1, 3, h, w, device=device, generator=rng) * .12
    clean = torch.stack((clean_left, clean_left.roll(-1, dims=-1)), dim=1)
    clean[:, 1, :, :, 17:22] = .30
    guides = torch.full((1, 2, 6, h, w), .5, device=device)
    guides[:, :, -1] = 1.
    level = geo.levels[1]
    loss_geometry = geo.to_loss_geometry()
    assert (loss_geometry["target_to_source_mask"] < level.valid).any()
    clean_linear = pu_decode(clean)

    def noisy_inputs():
        noise = torch.randn(clean.shape, device=device, generator=rng) * .045
        return torch.cat(((clean + noise).clamp(.05, .60), guides), dim=2)

    def loss(prediction):
        pred_linear = pu_decode(prediction.clamp(.02, .80))
        return (
            pu_reconstruction_loss(pred_linear, clean_linear)
            + .05 * residual_binocular_consistency_loss(pred_linear, clean_linear, loss_geometry)
        )

    held_out = noisy_inputs()
    results = {}
    for mode in ("stereo", "target-only"):
        rng.manual_seed(9922)
        model = little_model().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=.005)
        with torch.no_grad():
            initial = loss(model(held_out, geo, cross_eye_mode=mode)).item()
        training = []
        for _ in range(36):
            optimizer.zero_grad(set_to_none=True)
            score = loss(model(noisy_inputs(), geo, cross_eye_mode=mode))
            score.backward()
            optimizer.step()
            training.append(score.item())
        with torch.no_grad():
            output = model(held_out, geo, cross_eye_mode=mode)
            final = loss(output).item()
            mae = (output - clean).abs().mean().item()
            ablated = loss(model(held_out, geo, cross_eye_mode="target-only")).item()
        assert final < .90 * initial
        assert sum(training[-5:]) < .90 * sum(training[:5])
        results[mode] = dict(initial=initial, final=final, mae=mae, ablated=ablated)
    print(f"\n36-step held-out synthetic metrics ({device}): {results}")
    assert results["stereo"]["final"] < results["target-only"]["final"]
    assert results["stereo"]["mae"] < results["target-only"]["mae"]
    assert results["stereo"]["final"] < results["stereo"]["ablated"]


def test_p0_corrupt_eye_backward_no_nan_gradients():
    """Corrupt right eye must not poison shared backbone or left-input gradients."""
    rng = torch.Generator().manual_seed(701)
    geo = geometry()
    for mode, g in (("target-only", geo), ("stereo", masked(geo)), ("stereo", geo)):
        model = little_model()
        activate(model)
        x = torch.rand(1, 2, 9, 32, 48, generator=rng)
        x[:, 1] = float("nan")
        x = x.detach().requires_grad_()
        out = model(x, g, cross_eye_mode=mode)
        assert torch.isfinite(out[:, 0]).all()
        out[:, 0].square().mean().backward()
        assert torch.isfinite(x.grad).all(), f"non-finite input grad in {mode}"
        assert torch.count_nonzero(x.grad[:, 1]) == 0
        for name, param in model.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"non-finite grad on {name} in {mode}"


def test_p0_affinity_per_tap_occluder_rejection():
    """Quarter-pixel shift toward a foreground occluder must be rejected across all 4 taps."""
    h, w = 16, 16
    head = StereoAffinityKernelHead(8, use_residual=False)
    features = torch.zeros(1, 2, 8, h // 2, w // 2)
    raw = torch.zeros(1, 2, 9, h, w)
    # Right eye: black background at depth 2.0, white occluder at x=9 with depth 0.5.
    raw[:, 1, :3, :, 9] = 1.0
    other_depth = torch.full((1, 2, 1, h, w), 2.0)
    other_depth[:, 0, :, :, 9] = 0.5  # other_depth[eye=0] stores right eye's depth
    # Left eye pixel (8, 8) projects to right-eye px = 8.25 (quarter pixel toward occluder at x=9).
    gx = ((8.25 + 0.5) * 2.0 / w) - 1.0
    gy = ((8.0 + 0.5) * 2.0 / h) - 1.0
    grid = torch.full((1, 2, h, w, 2), 2.0)
    grid[0, 0, 8, 8] = torch.tensor((gx, gy))
    valid = torch.zeros(1, 2, 1, h, w)
    valid[0, 0, 0, 8, 8] = 1.0
    pred_depth = torch.full((1, 2, 1, h, w), 2.0)
    from stereo_oidn.epipolar_geometry import EpipolarLevel
    level = EpipolarLevel(
        grid=grid, epipolar_dir=torch.zeros_like(grid), valid=valid,
        target_depth=pred_depth, predicted_other_depth=pred_depth,
        other_depth=other_depth, other_surface_valid=torch.ones_like(valid),
    )
    rgb = raw[:, :, :3].flatten(0, 1).float()
    embed = torch.zeros(2, 8, h, w)
    inv_temp = torch.ones(2, 1, h, w)
    other_rgb, _, tap_valid = head._cross_tap(rgb, embed, inv_temp, torch.ones(2, 1, h, w, dtype=torch.bool), level, (1, 2))
    assert not bool(tap_valid[0, 0, 8, 8].item())
    assert float(other_rgb[0, :, 8, 8].abs().max().item()) == 0.0
    # Standalone stereo affinity head must reject missing scale-1 geometry.
    with pytest.raises(ValueError, match="scale-1 EpipolarLevel"):
        head(features, raw, None, cross_eye_mode="stereo")


def test_p1_independent_reflection_and_degenerate_epipolar():
    """Reflection candidate stays valid off-screen from primary; zero-baseline masks noncentral offsets."""
    # 1. Zero-baseline degenerate camera masks noncentral offsets while keeping center (index 2).
    geo0 = geometry(baseline=0.0)
    level0 = geo0.levels[4]
    attn = GeometryGuidedEpipolarAttention(8, window_radius=2)
    activate(attn)
    feat = torch.rand(1, 2, 8, 8, 12)
    _, dbg0 = attn(feat, level0, return_debug=True)
    cv = dbg0["cross_valid"]  # [1, 2, 5, 8, 12]
    assert cv[:, :, 2].all()
    assert not cv[:, :, (0, 1, 3, 4)].any()

    # 2. Reflection validity is independent of primary projection validity, and causally active.
    geo = geometry(reflection=True)
    lvl = geo.levels[4]
    lvl_refl_only = replace(lvl, valid=torch.zeros_like(lvl.valid))
    out_base, dbg_refl = attn(feat, lvl_refl_only, return_debug=True)
    assert not dbg_refl["cross_valid"][:, :, :-1].any()
    assert dbg_refl["cross_valid"][:, :, -1].any()
    perturbed = feat.clone()
    perturbed[:, 1] = perturbed[:, 1].flip(-1)
    out_pert = attn(perturbed, lvl_refl_only)
    assert (out_pert[:, 0] - out_base[:, 0]).abs().max() > 1e-4


def test_p1_loss_adapter_and_amp_simplegate_range_and_active_grads():
    """Verify loss adapter, FP16 AMP SimpleGate overflow guard, and active-gate gradients."""
    geo = geometry()
    loss_geo = geo.to_loss_geometry()
    a = torch.rand(1, 2, 3, 32, 48)
    b = torch.rand(1, 2, 3, 32, 48)
    assert residual_binocular_consistency_loss(a, b, loss_geo).item() > 0.0
    assert residual_binocular_consistency_loss(a, a, loss_geo).item() == 0.0

    # Active-gate gradient coverage + checkpointing parity.
    model = little_model()
    activate(model)
    ckpt = little_model(activation_checkpointing=True)
    ckpt.load_state_dict(model.state_dict(), strict=True)
    x = torch.rand(1, 2, 9, 32, 48)
    y1 = model(x, geo)
    y2 = ckpt(x, geo)
    torch.testing.assert_close(y1, y2, rtol=0, atol=0)
    y1.square().mean().backward()
    y2.square().mean().backward()
    nonzero_qkv = any(
        "qkv_proj" in name and param.grad is not None and param.grad.abs().max() > 0
        for name, param in model.named_parameters()
    )
    nonzero_geo = any(
        "geo_bias" in name and param.grad is not None and param.grad.abs().max() > 0
        for name, param in model.named_parameters()
    )
    assert nonzero_qkv and nonzero_geo
    for p, q in zip(model.parameters(), ckpt.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-4)

    # AMP FP16 SimpleGate overflow stress test (bias=300 -> 300*300=90000 > FP16 max 65504).
    if torch.cuda.is_available():
        head = StereoAffinityKernelHead(8).cuda()
        with torch.no_grad():
            head.predict_in.weight.zero_()
            head.predict_in.bias.fill_(300.0)
        raw = torch.rand(1, 2, 9, 32, 48, device="cuda")
        f = torch.rand(1, 2, 8, 16, 24, device="cuda")
        lvl = geometry(device="cuda").levels[1]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            out = head(f, raw, lvl)
        assert torch.isfinite(out).all()

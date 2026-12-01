"""From-scratch Stereo-EpiNAFNet pilot training and full-frame evaluation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import logging
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .epinaf_model import EpiNAFConfig, StereoEpiNAFNet, build_epinaf_model
from .epinaf_pilot_data import (
    EpiNAFPilotDataset, PilotSampleRecord, build_pilot_geometry, hable_srgb,
    is_kitchen_scene, load_pilot_samples, mask_cross_eye_dropout, select_stratified_pairs,
)
from .io import write_json
from .losses import _ssim_components, pu_decode, pu_encode, pu_reconstruction_loss, residual_binocular_consistency_loss
from .transfers import warp_other_to_target


@dataclass(frozen=True)
class PilotVariant:
    preset: str
    use_residual: bool
    cross_eye_mode: str
    cross_eye_dropout: float
    residual_bound: float = 0.25


PILOT_VARIANTS = {
    "fast-stereo-nores": PilotVariant("fast", False, "stereo", 0.15),
    "fast-mono-nores": PilotVariant("fast", False, "target-only", 0.0),
    "fast-stereo-res005": PilotVariant("fast", True, "stereo", 0.15, 0.05),
    "balanced-stereo-nores": PilotVariant("balanced", False, "stereo", 0.15),
    "balanced-mono-nores": PilotVariant("balanced", False, "target-only", 0.0),
}
PRIMARY_VARIANTS = ("fast-stereo-nores", "fast-mono-nores", "fast-stereo-res005")
PILOT_TRAIN_SCENES = ("bathroom", "living-room-2", "modern-hall", "staircase", "bathroom2", "living-room")
_CHECKPOINT_SCHEMA = "tauray.stereo-epinaf-pilot.v1"
_LOGGER = logging.getLogger(__name__)


def pilot_loss(pred_pu: Tensor, target_linear: Tensor, geometry, *, binocular_weight=0.05, hdr_rel_weight=0.02):
    """FP32 objective with targets in the same exposed space as the prediction."""
    with torch.autocast(device_type=pred_pu.device.type, enabled=False):
        pred_pu = pred_pu.float().clamp(0.0, 1.0)
        pred_linear = pu_decode(pred_pu)
        target_linear = target_linear.float()
        reconstruction = pu_reconstruction_loss(pred_linear, target_linear)
        binocular = pred_pu.new_zeros(())
        if binocular_weight:
            binocular = residual_binocular_consistency_loss(
                pred_pu, pu_encode(target_linear), geometry.to_loss_geometry(),
            )
        hdr_relative = ((pred_linear - target_linear).abs() / (target_linear.detach() + 0.05)).mean()
        total = reconstruction + binocular_weight * binocular + hdr_rel_weight * hdr_relative
    return {"total": total, "reconstruction": reconstruction, "binocular": binocular, "hdr_relative": hdr_relative}


def _resolve_samples(samples, cameras_map=None):
    return load_pilot_samples(samples, cameras_map=cameras_map) if isinstance(samples, (str, Path)) else list(samples)


def _training_records(samples, train_scenes):
    available = {
        sample.scene for sample in samples
        if not (is_kitchen_scene(sample.scene) or is_kitchen_scene(sample.capture_scene or ""))
    }
    if train_scenes is None:
        if set(PILOT_TRAIN_SCENES) <= available:
            train_scenes = PILOT_TRAIN_SCENES
        elif len(available) > len(PILOT_TRAIN_SCENES):
            raise ValueError("choose the pilot training scenes explicitly for a noncanonical manifest with more than six")
        else:
            train_scenes = sorted(available)
    if missing := set(train_scenes) - available:
        raise ValueError(f"missing or reserved pilot training scenes: {', '.join(sorted(missing))}")
    return [sample for sample in samples if sample.scene in train_scenes]


def _use_device(device):
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def _collate_training(items):
    batch = {key: torch.stack([item[key] for item in items])
             for key in ("input", "target", "depth", "inverse_projections", "inverse_views")}
    batch["exposure"] = torch.tensor([item["exposure"] for item in items], dtype=torch.float32)
    batch["drop_cross_eye"] = torch.tensor([item["drop_cross_eye"] for item in items], dtype=torch.bool)
    if any(item["reflection_hit_dist"] is not None for item in items):
        batch["reflection_hit_dist"] = torch.stack([
            item["reflection_hit_dist"] if item["reflection_hit_dist"] is not None else torch.zeros_like(item["depth"])
            for item in items
        ])
    return batch


def _geometry_for_batch(batch, scales):
    return build_pilot_geometry(
        batch["depth"], batch["inverse_projections"], batch["inverse_views"], scales, batch.get("reflection_hit_dist"),
    )


def _epoch_indices(count, draws, generator):
    indices = []
    for draw in range(math.ceil(draws / count)):
        indices.extend((index, draw) for index in torch.randperm(count, generator=generator).tolist())
    return indices[:draws]


def _model_sha256(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(f"{name}\0{value.dtype}\0{tuple(value.shape)}\0".encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _atomic_torch_save(state, path):
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("schema") != _CHECKPOINT_SCHEMA:
        raise ValueError(f"{path}: expected a Stereo-EpiNAFNet pilot checkpoint")
    if state["model_sha256"] != _model_sha256(state["model"]):
        raise ValueError(f"{path}: model SHA-256 verification failed")
    return state


def _lr_schedule(step, steps):
    warmup = min(max(1, round(steps * 0.05)), steps - 1)
    if step < warmup:
        return (step + 1) / (warmup + 1)
    progress = min(1.0, (step - warmup) / max(1, steps - warmup - 1))
    return 0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2


def train_pilot_run(
    samples: Sequence[PilotSampleRecord] | str | Path, output_dir: str | Path, *,
    variant="fast-stereo-nores", epochs=20, steps_per_epoch=None, batch_size=1, grad_accum=1,
    crop_size=(384, 384), gain_range=(0.25, 4.0), align_disparity=True, cross_eye_dropout=None,
    binocular_weight=None, hdr_rel_weight=0.02, max_lr=3e-4, max_pairs=96, seed=20261202,
    resume=False, device=None, cameras_map=None, num_workers=0, stop_after_epoch=None,
    activation_checkpointing=True, train_scenes=None,
) -> dict:
    """Run one named pilot variant and save resumable checkpoints at epoch boundaries.

    Steps count minibatches. Short accumulation groups are weighted by pair
    count. Stop after an epoch with the planned horizon intact for an exact
    schedule resume, or extend epochs to recompute the remaining LR schedule.
    """
    spec = PILOT_VARIANTS[variant]
    device = _use_device(device)
    amp = device.type == "cuda"
    if min(epochs, batch_size, grad_accum) < 1 or num_workers < 0 or (steps_per_epoch is not None and steps_per_epoch < 1):
        raise ValueError("epochs, batch size, accumulation and steps must be positive, and workers nonnegative")
    if stop_after_epoch is not None and not 1 <= stop_after_epoch <= epochs:
        raise ValueError("stop_after_epoch must be inside the training horizon")
    if isinstance(crop_size, int):
        crop_size = (crop_size, crop_size)
    crop_size = tuple(crop_size)
    records = _training_records(_resolve_samples(samples, cameras_map), train_scenes)
    selected = select_stratified_pairs(records, max_pairs=max_pairs, seed=seed)
    if not selected:
        raise ValueError("no eligible training samples remain after kitchen exclusion")
    dropout = spec.cross_eye_dropout if cross_eye_dropout is None else cross_eye_dropout
    if not 0 <= dropout <= 1:
        raise ValueError("cross_eye_dropout must be in [0, 1]")
    stereo = spec.cross_eye_mode == "stereo"
    dropout = dropout if stereo else 0.0
    if binocular_weight is None:
        binocular_weight = 0.05 if stereo else 0.0
    if not 0 < max_lr < math.inf or any(not 0 <= weight < math.inf for weight in (binocular_weight, hdr_rel_weight)):
        raise ValueError("learning rate must be positive and loss weights nonnegative and finite")

    model = build_epinaf_model(
        spec.preset, seed=seed, use_residual=spec.use_residual, residual_bound=spec.residual_bound,
        tlc_patch_size=crop_size, activation_checkpointing=activation_checkpointing, fp32_attention_sampling=True,
    ).to(device)
    dataset = EpiNAFPilotDataset(
        selected, crop_size=crop_size, align_disparity=align_disparity, gain_range=gain_range,
        cross_eye_mode=spec.cross_eye_mode, cross_eye_dropout_prob=dropout, seed=seed,
        attention_scales=model.attention_scales, build_geometry=False,
    )
    draws = len(dataset) if steps_per_epoch is None else steps_per_epoch * batch_size
    steps = math.ceil(draws / batch_size)
    updates_per_epoch = math.ceil(steps / grad_accum)
    pilot_config = {
        "variant": variant, "epochs": epochs, "steps_per_epoch": steps, "draws_per_epoch": draws,
        "batch_size": batch_size, "grad_accum": grad_accum, "crop_size": crop_size,
        "gain_range": tuple(gain_range), "align_disparity": align_disparity, "cross_eye_dropout": dropout,
        "cross_eye_mode": spec.cross_eye_mode, "binocular_weight": binocular_weight,
        "hdr_rel_weight": hdr_rel_weight, "max_lr": max_lr, "max_pairs": max_pairs,
        "seed": seed, "amp": amp, "train_scenes": tuple(sorted({sample.scene for sample in selected})),
    }
    sample_ids = [sample.id for sample in selected]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    latest, final = output_dir / "latest.training.pth", output_dir / "final.pth"
    if not resume and (latest.exists() or final.exists()):
        raise FileExistsError(f"{output_dir}: checkpoint already exists, use --resume or another output directory")
    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=1e-4)
    lr_factor = lambda step: _lr_schedule(step, epochs * updates_per_epoch)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler(device.type, init_scale=1024.0, enabled=amp)
    start, history = 0, []
    if resume:
        previous = _read_checkpoint(latest if resume is True else Path(resume))
        comparable = {key: value for key, value in previous["pilot_config"].items() if key != "epochs"}
        if (
            comparable != {key: value for key, value in pilot_config.items() if key != "epochs"}
            or previous["model_config"] != model.config.config_to_dict()
            or previous["sample_ids"] != sample_ids
        ):
            raise ValueError("resume requires the same pilot settings, model config, and selected sample IDs")
        start = previous["epoch"]
        if epochs < previous["pilot_config"]["epochs"]:
            raise ValueError("resume cannot shorten the planned training horizon")
        history = previous["history"]
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        scheduler.load_state_dict(previous["scheduler"])
        scaler.load_state_dict(previous["scaler"])
        if epochs != previous["pilot_config"]["epochs"]:
            for group, base in zip(optimizer.param_groups, scheduler.base_lrs):
                group["lr"] = base * lr_factor(scheduler.last_epoch)
            scheduler._last_lr = [group["lr"] for group in optimizer.param_groups]

    def save(epoch, path):
        state = model.state_dict()
        _atomic_torch_save({
            "schema": _CHECKPOINT_SCHEMA, "epoch": epoch, "model": state,
            "model_config": model.config.config_to_dict(), "model_sha256": _model_sha256(state),
            "pilot_config": pilot_config, "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "sample_ids": sample_ids, "history": history,
        }, path)

    end = stop_after_epoch if stop_after_epoch is not None else epochs
    if end < start:
        raise ValueError("stop_after_epoch precedes the resumed checkpoint")
    model.train()
    for epoch in range(start, end):
        dataset.set_epoch(epoch)
        generator = torch.Generator().manual_seed(seed + epoch)
        indices = _epoch_indices(len(dataset), draws, generator)
        loader = DataLoader(
            dataset, batch_size=batch_size, sampler=indices, collate_fn=_collate_training,
            num_workers=num_workers, pin_memory=amp, generator=generator,
        )
        totals = defaultdict(float)
        updates = skipped_updates = 0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader):
            batch = {key: value.to(device, non_blocking=amp) for key, value in batch.items()}
            value, target = batch["input"], batch["target"] * batch["exposure"].view(-1, 1, 1, 1, 1)
            geometry = None
            if stereo or binocular_weight:
                geometry = _geometry_for_batch(batch, model.attention_scales if stereo else ())
            model_geometry = (
                mask_cross_eye_dropout(geometry, batch["drop_cross_eye"])
                if geometry is not None and dropout and batch["drop_cross_eye"].any()
                else geometry
            )

            group_start = (step // grad_accum) * grad_accum * batch_size
            group_pairs = min(grad_accum * batch_size, draws - group_start)
            with torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled, deterministic=True, allow_tf32=False):
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    pred = model(value, model_geometry, cross_eye_mode=spec.cross_eye_mode)
                losses = pilot_loss(pred, target, geometry, binocular_weight=binocular_weight, hdr_rel_weight=hdr_rel_weight)
                logged = torch.stack([component.detach() for component in losses.values()]).tolist()
                if not all(map(math.isfinite, logged)):
                    raise FloatingPointError(f"{variant}: non-finite loss at epoch {epoch + 1}, batch {step + 1}")
                scaler.scale(losses["total"] * (len(value) / group_pairs)).backward()
            for key, loss in zip(losses, logged):
                totals[key] += loss * len(value)
            if (step + 1) % grad_accum == 0 or step + 1 == steps:
                scale = scaler.get_scale()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not amp)
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale:
                    scheduler.step()
                    updates += 1
                else:
                    skipped_updates += 1
                optimizer.zero_grad(set_to_none=True)
        if not updates:
            raise FloatingPointError(f"{variant}: no optimizer updates succeeded in epoch {epoch + 1}")
        history.append({
            "epoch": epoch + 1, "next_lr": scheduler.get_last_lr()[0],
            "optimizer_updates": updates, "amp_skipped_updates": skipped_updates,
            **{key: value / draws for key, value in totals.items()},
        })
        save(epoch + 1, latest)
        _LOGGER.info(
            "%s epoch %d/%d, loss %.6f, reconstruction %.6f, optimizer updates %d, AMP skips %d",
            variant, epoch + 1, epochs, history[-1]["total"], history[-1]["reconstruction"], updates, skipped_updates,
        )
    if start == end and not latest.is_file():
        save(end, latest)
    if end == epochs:
        save(end, final)
    return {
        "variant": variant, "epoch": end, "sample_ids": sample_ids,
        "pilot_config": pilot_config, "history": history,
        "checkpoint": str(final if end == epochs else latest),
    }


_METRIC_NAMES = (
    "hdr_rmse", "hdr_rel_rmse", "srgb_psnr", "srgb_ssim", "stereo_residual_rmse_srgb",
    "stereo_residual_rmse_pu", "edge_l1_srgb", "stereo_valid_fraction",
)


def _sobel_l1(diff):
    kernel = diff.new_tensor(((-1, 0, 1), (-2, 0, 2), (-1, 0, 1))) / 8
    kernels = torch.stack((kernel, kernel.T))[:, None].repeat(3, 1, 1, 1)
    gradients = F.conv2d(F.pad(diff, (1, 1, 1, 1), mode="replicate"), kernels, groups=3)
    return gradients.abs().mean()


def _stereo_residual_rmse(residual, loss_geometry, h, w):
    warped, valid = warp_other_to_target(
        residual, loss_geometry["target_to_source_grid"], loss_geometry["target_to_source_mask"],
    )
    error, valid = (residual - warped)[..., :h, :w], valid[..., :h, :w]
    mass = valid.sum(dim=(0, 2, 3, 4))
    squared = (error.square() * valid).sum(dim=(0, 2, 3, 4))
    return (squared / (3 * mass).clamp_min(1)).sqrt().mean()


def _measure_pair(pred, reference, exposure, loss_geometry, image_size):
    h, w = image_size
    pred_pu = pred.float().clamp(0, 1)
    linear = pu_decode(pred_pu) / exposure
    display, reference_display = hable_srgb(linear), hable_srgb(reference)
    display_residual = display - reference_display
    pu_residual = pred_pu - pu_encode(reference * exposure)
    hdr = linear[..., :h, :w].flatten(0, 1)
    target = reference[..., :h, :w].flatten(0, 1)
    x, y = (value[..., :h, :w].flatten(0, 1) for value in (display, reference_display))
    hdr_rmse = (hdr - target).square().mean(dim=(1, 2, 3)).sqrt()
    target_rms = target.square().mean(dim=(1, 2, 3)).sqrt()
    psnr = -10 * (x - y).square().mean(dim=(1, 2, 3)).clamp_min(1e-20).log10()
    ssim, _ = _ssim_components(x, y)
    result = torch.stack((
        hdr_rmse.mean(), (hdr_rmse / target_rms.clamp_min(1e-8)).mean(), psnr.mean(), ssim.mean(),
        _stereo_residual_rmse(display_residual, loss_geometry, h, w),
        _stereo_residual_rmse(pu_residual, loss_geometry, h, w),
        _sobel_l1(x - y), loss_geometry["target_to_source_mask"][..., :h, :w].mean(),
    )).tolist()
    if not all(map(math.isfinite, result)):
        raise FloatingPointError("non-finite pilot evaluation metric")
    return dict(zip(_METRIC_NAMES, result))


def _aggregate_pairs(rows):
    return {"pairs": len(rows), **{key: math.fsum(row[key] for row in rows) / len(rows) for key in _METRIC_NAMES}}


@torch.inference_mode()
def evaluate_pilot_checkpoint(
    checkpoint: str | Path, cohorts: Mapping[str, Sequence[PilotSampleRecord] | str | Path] | str | Path,
    *, device=None, cameras_map=None, tlc_patch_size=None, use_tlc=True,
    compare_no_tlc=False, report_path: str | Path | None = None,
) -> dict:
    """Evaluate full frames with fixed display exposure and noisy-only model exposure."""
    state = _read_checkpoint(checkpoint)
    config = EpiNAFConfig.from_config_dict(state["model_config"])
    device = _use_device(device)
    amp = device.type == "cuda"
    model = StereoEpiNAFNet(config).to(device).eval()
    model.load_state_dict(state["model"])
    pilot_config = state["pilot_config"]
    mode = pilot_config["cross_eye_mode"]
    if isinstance(cohorts, (str, Path)):
        cohorts = {"kitchen": [
            sample for sample in _resolve_samples(cohorts, cameras_map)
            if is_kitchen_scene(sample.scene) or is_kitchen_scene(sample.capture_scene or "")
        ]}
    patch = tuple(tlc_patch_size or pilot_config["crop_size"]) if use_tlc else None
    if compare_no_tlc and not use_tlc:
        raise ValueError("compare_no_tlc requires the primary TLC evaluation")
    model.set_tlc_patch_size(patch)
    report = {
        "variant": pilot_config["variant"], "checkpoint": str(checkpoint), "model_config": state["model_config"],
        "pilot_config": pilot_config, "model_sha256": state["model_sha256"], "tlc_patch_size": patch,
        "checkpoint_epoch": state["epoch"], "cohorts": {}, "per_pair": {},
        "metric_protocol": {
            "aggregation": "mean over eyes and then pairs", "display": "OIDN Hable and sRGB with display exposure 1",
            "inference_exposure": "noisy-only geometric mean across eyes",
            "hdr_rel_rmse": "HDR RMSE divided by reference RMS, per eye",
            "srgb_ssim": "7x7 Gaussian kernel (sigma=7/6) from stereo_oidn.losses._ssim_components",
            "stereo_residual": "conservative four-tap projected residuals, PU2 uses inference exposure",
        },
    }

    def predict(input_tensor, target, exposure, geometry, loss_geometry, image_size, cross_eye_mode):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            pred = model(input_tensor, geometry, cross_eye_mode=cross_eye_mode)
        with torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled, allow_tf32=False):
            return _measure_pair(pred, target, exposure, loss_geometry, image_size)

    if not cohorts:
        raise ValueError("at least one evaluation cohort is required")
    for cohort, source in cohorts.items():
        records = _resolve_samples(source, cameras_map)
        if cohort == "kitchen":
            records = [
                sample for sample in records
                if is_kitchen_scene(sample.scene) or is_kitchen_scene(sample.capture_scene or "")
            ]
        if not records:
            raise ValueError(f"evaluation cohort {cohort!r} contains no matching samples")
        dataset = EpiNAFPilotDataset(
            records, crop_size=None, training=False, cross_eye_mode=mode,
            attention_scales=model.attention_scales if mode == "stereo" else (), build_geometry=False,
        )
        runs = defaultdict(list)
        for index, record in enumerate(records):
            item = dataset[index]
            batch = {
                key: item[key][None].to(device)
                for key in ("input", "target", "depth", "inverse_projections", "inverse_views", "reflection_hit_dist")
                if item[key] is not None
            }
            geometry = _geometry_for_batch(batch, dataset.attention_scales)
            loss_geometry = geometry.to_loss_geometry()
            args = (batch["input"], batch["target"], item["exposure"], geometry, loss_geometry, item["image_size"])
            results = {"primary": predict(*args, mode)}
            if mode == "stereo" and cohort == "kitchen":
                results["causal_target_only"] = predict(*args, "target-only")
            if compare_no_tlc:
                model.set_tlc_patch_size(None)
                results["no_tlc"] = predict(*args, mode)
                model.set_tlc_patch_size(patch)
            for run, metrics in results.items():
                runs[run].append({"id": record.id, "reuse": record.reuse, "exposure": item["exposure"], **metrics})

        summary = {run: _aggregate_pairs(rows) for run, rows in runs.items()}
        if "causal_target_only" in summary:
            active, dropped = summary["primary"], summary["causal_target_only"]
            summary["causal_delta"] = {
                "direction": "stereo minus target-only",
                "delta_psnr": active["srgb_psnr"] - dropped["srgb_psnr"],
                "delta_hdr_rmse": active["hdr_rmse"] - dropped["hdr_rmse"],
                "delta_stereo_residual_rmse": active["stereo_residual_rmse_srgb"] - dropped["stereo_residual_rmse_srgb"],
                "delta_stereo_residual_rmse_pu": active["stereo_residual_rmse_pu"] - dropped["stereo_residual_rmse_pu"],
            }
        if compare_no_tlc:
            summary["tlc_delta"] = {key: summary["primary"][key] - summary["no_tlc"][key] for key in _METRIC_NAMES}
        report["cohorts"][cohort] = summary
        report["per_pair"][cohort] = dict(runs)
    if report_path is not None:
        write_json(report_path, report)
    return report

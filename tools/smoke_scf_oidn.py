#!/usr/bin/env python3
"""Read-only one-pair SCF acceptance with actual capture camera provenance.

Builds full-frame geometry, then runs a resized 192x192 CPU training smoke.
This is NOT a quality evaluation or formal training. Never changes NPZs or
existing checkpoints. Uses upstream OIDN PU, paired shared target exposure,
and official L1+MS-SSIM loss; all parameters remain trainable.

SCF is StereoFG-inspired, not an exact reproduction: physical virtual center,
per-source MLP importance, symmetric concat residual fusion, no history or
sampled/unsampled-eye branches. StereoFG source consulted at commit
85569503799cc7a632c019db122c2ac87d620e22, src/models/StereoFG/StereoFG.py.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'research/stereo_oidn'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--official-training', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--scene', default='bathroom')
    p.add_argument('--training-manifest', type=Path, help='Actual formal train membership overrides older source split labels')
    args = p.parse_args()
    if args.output.exists():
        p.error('output exists; choose a fresh acceptance report path')
    sys.path.insert(0, str(args.official_training))
    import numpy as np
    import torch
    import torch.nn.functional as F
    from color import autoexposure, PUTransferFunction
    from loss import get_loss_function
    from stereo_oidn.scf_geometry import geometry_from_ndc_capture
    from stereo_oidn.preprocess import read_exr
    from stereo_oidn.scf_model import MODEL_ID
    from stereo_oidn.train import build_model
    from stereo_oidn.oidn_weights import apply_official_mono_weights, validate_official_initialization_record
    import stereo_oidn.scf_model as implementation
    torch.set_num_threads(2)
    torch.manual_seed(20261007)
    manifest = json.loads(args.dataset.read_text())
    train_ids = None if args.training_manifest is None else {
        s['id'] for s in json.loads(args.training_manifest.read_text())['samples']}
    candidates = [s for s in manifest['samples'] if s['scene'] == args.scene and s['reuse'] == 'on'
                  and (s['id'] in train_ids if train_ids is not None else s['split'] == 'train')]
    if not candidates:
        p.error('no matching train sample; provide the actual --training-manifest when source split labels differ')
    sample = candidates[0]
    def resolve(record, parent):
        path = Path(record['path'])
        if not path.is_absolute():
            path = parent / path
        if digest(path) != record['sha256']:
            raise ValueError(f'hash mismatch: {path}')
        return path
    capture_path = resolve(manifest['capture_manifest'], args.dataset.parent)
    capture = json.loads(capture_path.read_text())
    matches = [s for s in capture['samples'] if s['scene'] == sample['capture_scene']
               and s['seed'] == sample['seed'] and s['reuse'] == sample['reuse']
               and s['frame'] == sample['source_frame']]
    if len(matches) != 1:
        raise ValueError(f'expected one capture record, got {len(matches)}')
    cameras = matches[0]['cameras']
    gp = resolve(sample['geometry_archive'], args.dataset.parent)
    sp = resolve(sample['sample_archive'], args.dataset.parent)
    tp = resolve(sample['static_archive'], args.dataset.parent)
    raw_depth_paths = [resolve(matches[0]['files'][eye]['depth'], capture_path.parent) for eye in ('left', 'right')]
    raw_depth = torch.from_numpy(np.stack([read_exr(path, 1) for path in raw_depth_paths]))[None]
    with np.load(gp) as z:
        depth = torch.from_numpy(z['depth'].copy())[None]
        visibility = torch.from_numpy(z['target_to_source_confidence'].copy())[None]
        old_mask = torch.from_numpy(z['eye_to_center_splat_mask'].copy())[None]
    geometry = geometry_from_ndc_capture(raw_depth, cameras, visibility=visibility)
    full = {}
    for scale, v in geometry.levels.items():
        old = F.interpolate(old_mask.flatten(0, 1), size=v.valid.shape[-2:], mode='nearest-exact').reshape_as(v.valid)
        added = (v.valid > 0) & (old <= 0)
        assert added.any(), 'real sample must demonstrate legacy-rejected positions remain geometrically usable'
        full[str(scale)] = dict(valid_fraction=v.valid.mean().item(),
                               legacy_mask_fraction=old.mean().item(),
                               newly_usable_fraction=added.float().mean().item())
    # Small forward/backward: keep full FoV, reduce only this smoke's resolution.
    size = (192, 192)
    def resize(x, mode='nearest-exact'):
        return F.interpolate(x.flatten(0, 1).float(), size=size, mode=mode).reshape(1, 2, x.shape[2], *size)
    small_geometry = geometry_from_ndc_capture(resize(raw_depth), cameras, visibility=resize(visibility))
    with np.load(sp) as z:
        color = torch.from_numpy(z['color'].copy())[None]
        albedo = torch.from_numpy(z['albedo'].copy())[None]
        normal = torch.from_numpy(z['normal'].copy())[None]
    with np.load(tp) as z:
        target_array = z['target'].copy()
    eye_exposure = [float(autoexposure(np.moveaxis(np.maximum(t, 0), 0, -1))) for t in target_array]
    exposure = math.sqrt(eye_exposure[0] * eye_exposure[1])
    transfer = PUTransferFunction()
    noisy_pu = transfer.forward(resize(color, 'area').clamp_min(0) * exposure).clamp(max=1)
    target = transfer.forward(resize(torch.from_numpy(target_array)[None], 'area').clamp_min(0) * exposure).clamp(max=1)
    n = resize(normal)
    n = F.normalize(n, dim=2, eps=1e-8).clamp(-1, 1) * .5 + .5
    x = torch.cat((noisy_pu, resize(albedo).clamp(0, 1), n), 2)
    model, config = build_model(MODEL_ID)
    initialization = apply_official_mono_weights(model, args.weights)
    validate_official_initialization_record(initialization, model_id=MODEL_ID)
    objective = get_loss_function(argparse.Namespace(features=['hdr', 'alb', 'nrm'],
                                  loss='l1_msssim', msssim_weights=[.2]*5))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    losses = []
    for _ in range(3):
        optimizer.zero_grad()
        output = model(x, small_geometry)
        loss = objective(output.flatten(0, 1), target.flatten(0, 1))
        assert torch.isfinite(loss)
        loss.backward()
        assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in model.parameters())
        optimizer.step()
        losses.append(loss.item())
    changed = [k for k, v in model.state_dict().items() if not torch.equal(before[k], v)]
    assert any(k.startswith('source_importance.') for k in changed)
    assert any(k.startswith('center_fusion.') for k in changed)
    assert any(k.startswith('mono.') for k in changed)
    sources = [REPO/'research/stereo_oidn/stereo_oidn'/name for name in
               ('scf_model.py', 'scf_geometry.py', '__init__.py', 'train.py', 'oidn_weights.py')]
    result = dict(passed=True, scope='CPU acceptance only; NOT quality or GPU performance',
                  python=sys.executable, torch=torch.__version__, imported_code=implementation.__file__,
                  git_head=subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
                  source_hashes={str(f): digest(f) for f in sources},
                  model_config=config, initialization=initialization, sample_id=sample['id'],
                  dataset_sha256=digest(args.dataset), capture_manifest_sha256=digest(capture_path),
                  camera_record_sha256=hashlib.sha256(json.dumps(cameras, sort_keys=True).encode()).hexdigest(),
                  archive_hashes={str(f): digest(f) for f in (gp, sp, tp, *raw_depth_paths)},
                  training_manifest_sha256=None if args.training_manifest is None else digest(args.training_manifest),
                  full_resolution=list(depth.shape[-2:]), full_geometry=full,
                  smoke_resolution=list(size), losses=losses, optimizer_updates=3,
                  shared_exposure=exposure, parameters=sum(q.numel() for q in model.parameters()),
                  changed_tensors=changed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({k: result[k] for k in ('passed', 'sample_id', 'full_geometry', 'losses', 'parameters')}, indent=2))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Bounded migration probes; never invoke archived task controllers.

Each model is imported in a fresh process. Original checkpoints are read-only.
GPU probes use actual archived full-frame training inputs and geometry. This
tool reports training-path forward results, not live-renderer latency/quality.
"""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
SNAP = REPO / 'research/migrations/selected_training_live_20261111'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def probe(args):
    import torch
    torch.set_num_threads(4)
    inventory = json.loads((SNAP / 'inventory.json').read_text())
    row = next(m for m in inventory['models'] if m['name'] == args.model)
    deployment = args.deployment.resolve()
    relocate = lambda path: deployment / path.lstrip('/')
    home = relocate(row['status_path']).parents[2]
    sys.path.insert(0, str(home))
    if args.model.startswith('mono-'):
        c = importlib.import_module('core')
        net = c.PairNetwork('mono-ft')
    elif args.model.startswith('high-'):
        c = importlib.import_module('high_common')
        net = c.Pair()
    else:
        c = importlib.import_module('common')
        net = c.Pair()
    checkpoint = relocate(row['checkpoint'])
    status = json.loads(relocate(row['status_path']).read_text())
    expected_file = next(r['sha256'] for r in inventory['files'] if r['original'] == row['checkpoint'])
    assert sha(checkpoint) == expected_file
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    net.load_state_dict(state['model_state'], strict=True)
    digest = c.state_hash(net)
    assert digest == status['model_sha256']
    result = dict(name=args.model, epoch=row['epoch'], checkpoint=str(checkpoint),
                  checkpoint_sha256=expected_file, state_hash=digest, strict_load=True,
                  implementation=str(Path(c.__file__).resolve()), gpu_forward=False)
    if args.gpu:
        assert torch.cuda.is_available()
        base = c if args.model.startswith('mono-') else c.base
        if args.model.startswith('mono-'):
            dataset = c.PairedDataset('off' if args.model.endswith('-off') else 'on', smoke=True)
        else:
            dataset = c.Dataset(smoke=True)
        batch = torch.utils.data.default_collate([dataset[0]])
        x, y = batch['input'].cuda(), batch['target'].cuda()
        geometry = {k: v.cuda().float() for k, v in batch.get('geometry', {}).items()}
        net = net.cuda().eval()
        def forward():
            return net(x) if args.model.startswith('high-') else net(x, geometry)
        with torch.inference_mode(), torch.autocast('cuda'):
            output = forward()
        assert output.shape == y.shape and bool(torch.isfinite(output).all())
        result.update(gpu_forward=True, input_shape=list(x.shape), output_shape=list(output.shape),
                      sample_id=batch['id'], gpu=torch.cuda.get_device_name(),
                      capability=list(torch.cuda.get_device_capability()), torch=torch.__version__,
                      finite=True, output_abs_max=float(output.abs().max()),
                      peak_memory_bytes=torch.cuda.max_memory_allocated())
        del output
        if args.backward:
            # A separate smoke update, not a continuation of the epoch-2000 run.
            # Repeat one real sample to preserve the archived global batch count.
            config_files = list((home / 'config').glob(args.model + '.json'))
            assert len(config_files) == 1, config_files
            cfg = json.loads(config_files[0].read_text())
            accum = int(cfg['global_pair_batch'])
            assert 1 <= accum <= 64
            net.train()
            optimizer = torch.optim.Adam(net.parameters(), lr=1e-6)
            scaler = torch.amp.GradScaler(init_scale=32.)
            objective = base.official_loss().cuda()
            before = c.state_hash(net)
            for _ in range(accum):
                with torch.autocast('cuda'):
                    output = forward()
                    loss = objective(output.flatten(0, 1), y.flatten(0, 1))
                assert bool(torch.isfinite(loss))
                scaler.scale(loss / accum).backward()
                del output
            scaler.unscale_(optimizer)
            assert all(bool(torch.isfinite(p.grad).all()) for p in net.parameters() if p.grad is not None)
            scaler.step(optimizer)
            scaler.update()
            after = c.state_hash(net)
            assert after != before
            smoke = args.output / args.model / 'smoke.training.pth'
            smoke.parent.mkdir(exist_ok=True)
            torch.save(dict(model_state=net.state_dict(), optimizer=optimizer.state_dict(),
                            scaler=scaler.state_dict(), source_checkpoint=str(checkpoint),
                            global_pair_batch=accum, gradient_accumulation=accum,
                            smoke_repeated_sample=True), smoke)
            saved = torch.load(smoke, map_location='cpu', weights_only=True)
            net.load_state_dict(saved['model_state'], strict=True)
            optimizer.load_state_dict(saved['optimizer'])
            scaler.load_state_dict(saved['scaler'])
            assert scaler.state_dict() == saved['scaler']
            assert c.state_hash(net) == after
            for key, value in optimizer.state_dict()['state'].items():
                for field, tensor in value.items():
                    expected = saved['optimizer']['state'][key][field]
                    if torch.is_tensor(tensor):
                        assert torch.equal(tensor.cpu(), expected)
            result.update(backward=True, optimizer_updated=True, save_restore=True,
                          smoke_checkpoint=str(smoke), smoke_sha256=sha(smoke),
                          global_pair_batch=accum, loss=float(loss.detach()),
                          peak_memory_bytes=torch.cuda.max_memory_allocated())
    result['imports'] = sorted({str(Path(m.__file__).resolve()) for m in list(sys.modules.values())
                                if getattr(m, '__file__', None) and str(m.__file__).startswith(str(deployment))})
    write(args.output / (args.model + '.json'), result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--deployment', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--backward', action='store_true')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if a.backward and not a.gpu:
        p.error('--backward requires --gpu')
    if a.model:
        return probe(a)
    models = json.loads((SNAP / 'inventory.json').read_text())['models']
    results = []
    for row in models:
        cmd = [sys.executable, __file__, '--deployment', str(a.deployment), '--output', str(a.output), '--model', row['name']]
        if a.gpu:
            cmd.append('--gpu')
        if a.backward:
            cmd.append('--backward')
        with (a.output / (row['name'] + '.log')).open('w') as log:
            run = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        results.append(dict(name=row['name'], passed=run.returncode == 0, returncode=run.returncode))
        write(a.output / 'summary.json', dict(models=results, complete=len(results) == len(models) and all(r['passed'] for r in results)))
        print(row['name'], 'PASS' if run.returncode == 0 else 'FAIL', flush=True)
    if not all(r['passed'] for r in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()

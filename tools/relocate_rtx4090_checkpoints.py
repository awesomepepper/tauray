#!/usr/bin/env python3
"""Create separate single-GPU checkpoint copies without changing tensor state.

These are migration artifacts, not authorization to train past epoch 2000.
Original per-rank RNG states are retained for audit; changing world size does
not provide bitwise continuation. Mono-FT has no archived optimizer state.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

REPO = Path(__file__).resolve().parents[1]


def tensor_hash(value):
    import torch
    h = hashlib.sha256()
    def visit(v, key=''):
        if torch.is_tensor(v):
            t = v.detach().cpu().contiguous()
            h.update(key.encode())
            h.update(str((t.dtype, tuple(t.shape))).encode())
            h.update(t.numpy().tobytes())
        elif isinstance(v, dict):
            for k in sorted(v, key=str):
                visit(v[k], key + '/' + str(k))
        elif isinstance(v, (tuple, list)):
            for k, item in enumerate(v):
                visit(item, key + '/' + str(k))
    visit(value)
    return h.hexdigest()


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--deployment', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    report = json.loads((a.deployment / 'relocation-report.json').read_text())
    mapping = report['mappings']
    pattern = re.compile('|'.join(re.escape(s) for s in sorted(mapping, key=len, reverse=True)))
    def relocate(v):
        if isinstance(v, str):
            return pattern.sub(lambda m: mapping[m.group()], v)
        if isinstance(v, dict):
            return {k: relocate(item) for k, item in v.items()}
        if isinstance(v, list):
            return [relocate(item) for item in v]
        if isinstance(v, tuple):
            return tuple(relocate(item) for item in v)
        return v
    inventory = json.loads((REPO / 'research/migrations/selected_training_live_20261111/inventory.json').read_text())
    results = []
    for row in inventory['models']:
        full = row.get('full_training_state')
        if not full:
            results.append(dict(name=row['name'], full_state_available=False))
            continue
        source = a.deployment / full['path'].lstrip('/')
        assert hashlib.sha256(source.read_bytes()).hexdigest() == full['sha256']
        saved = torch.load(source, map_location='cpu', weights_only=False)
        weights = torch.load(a.deployment / row['checkpoint'].lstrip('/'),
                             map_location='cpu', weights_only=True)
        assert tensor_hash(saved['model_state']) == tensor_hash(weights['model_state'])
        before = tensor_hash(saved)
        migrated = relocate(saved)
        cfg = migrated['config']
        batch = int(cfg['global_pair_batch'])
        cfg.update(world_size=1, per_rank_pair_batch=1, gradient_accumulation=batch,
                   output=str(a.output / row['name'] / 'future-training-output'))
        assert tensor_hash(migrated) == before
        migrated['migration'] = dict(source=str(source), source_sha256=full['sha256'],
                                     original_config=saved['config'], original_world_size=saved['config']['world_size'],
                                     bitwise_continuation=False, original_rank_rng_retained=True,
                                     training_not_started=True)
        target = a.output / (row['name'] + '.training.pth')
        torch.save(migrated, target)
        restored = torch.load(target, map_location='cpu', weights_only=False)
        # Migration metadata contains a duplicate original config but no tensors.
        assert tensor_hash(restored) == before
        results.append(dict(name=row['name'], full_state_available=True, output=str(target),
                            original_sha256=full['sha256'], tensor_state_sha256=before,
                            saved_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                            all_tensors_unchanged=True, global_pair_batch=batch,
                            model_matches_final_checkpoint=True,
                            original_world_size=saved['config']['world_size'], world_size=1,
                            original_ranks=list(saved['ranks']) if isinstance(saved['ranks'], dict) else len(saved['ranks'])))
        print(row['name'], 'tensor-preserving migration PASS', flush=True)
    (a.output / 'report.json').write_text(json.dumps(dict(models=results, training_started=False), indent=2) + '\n')


if __name__ == '__main__':
    main()

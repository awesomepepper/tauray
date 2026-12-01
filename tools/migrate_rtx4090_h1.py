#!/usr/bin/env python3
"""Verify and relocate the separately transferred H1 addon; never rebuild data."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent
OLD = '/data3/syq/stereo-oidn-scf-h1-20261027'
SOURCE = ROOT / 'addons/scf-h1-20261027'
SNAP = REPO / 'research/migrations/scf_h1_20261111'
DEP = REPO / 'research/deployments/rtx4090-h1'
MAIN = REPO / 'research/deployments/rtx4090'
CP = 'on/results/scf-h1-on/attempts/1793812104248581116/checkpoints/epoch-2000.pth'
CP_SHA = 'ee9d69aefeca5d5e4ef6cb0f0ab2d2ebabedff6d6f944c7141566d0f7fb1f719'


def read(p):
    return json.loads(Path(p).read_text())


def write(p, v):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, indent=2, allow_nan=False) + '\n')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def mappings():
    return {**read(MAIN / 'relocation-report.json')['mappings'], OLD: str(DEP)}


def relocate(text):
    mapping = mappings()
    pattern = re.compile('|'.join(re.escape(k) for k in sorted(mapping, key=len, reverse=True)))
    return pattern.sub(lambda m: mapping[m.group()], text)


def verify(source=SOURCE):
    """All 681 legacy approval records and every indexed cache, without exclusions."""
    main_snap = REPO / 'research/migrations/selected_training_live_20261111'
    inventory = {r['original']: r for r in read(main_snap / 'inventory.json')['files']}
    checked = {}

    def original(path, expected=None):
        if path.startswith(OLD + '/'):
            target = source / path[len(OLD) + 1:]
            digest = checked.setdefault(str(target), None)
            if digest is None:
                digest = checked[str(target)] = sha(target)
        else:
            row = inventory[path]
            target = (main_snap / row['path']) if row['category'] == 'source' else Path(relocate(path))
            digest = checked.setdefault(str(target), None)
            if digest is None:
                digest = checked[str(target)] = sha(target)
            assert digest == row['sha256'], target
        if expected is not None:
            assert digest == expected, (path, digest, expected)
        return target

    approval = read(source / 'on/audits/approved.json')
    assert approval['complete']
    for old, expected in approval['files'].items():
        original(old, expected)
    index = read(source / 'on/geometry-index.json')
    assert index['complete']
    geometries = {}
    unavailable_capture_provenance = {}
    for sample, entry in index['samples'].items():
        ready = original(entry['ready']['path'], entry['ready']['sha256'])
        assert ready.stat().st_size == entry['ready']['bytes']
        capture = entry['capture']
        if capture['path'] in inventory:
            original(capture['path'], capture['sha256'])
        else:
            # Historical RAW is not an input to consuming a verified cache.
            # Report it explicitly as unavailable; never pretend it was checked.
            unavailable_capture_provenance[capture['path']] = capture
        info = read(ready)
        assert info['identity']['scales'] == [1]
        assert info['identity']['padding_yx'] == [0, 512]
        assert info['size'] == [1760, 1680] and info['center_size'] == [1760, 2704]
        assert set(info['files']) == {'1_' + s + '.npy' for s in ('grid','valid','center_depth','visibility')}
        assert ready.parent.name == entry['key']
        for name, digest in info['files'].items():
            original(str(Path(entry['ready']['path']).parent / name), digest)
        geometries[entry['key']] = dict(ready_sha256=sha(ready), files=info['files'])
    assert {p.name for p in (source / 'on/geometry').iterdir() if p.is_dir()} == set(geometries)
    assert sha(source / CP) == CP_SHA
    assert read(source / 'status.json')['checkpoint_sha256'] == CP_SHA
    full = source / 'on/results/scf-h1-on/latest.training.pth'
    assert full.is_file()
    return dict(complete=True, source=str(source), checkpoint=str(source / CP), checkpoint_sha256=CP_SHA,
                full_state=str(full), full_state_sha256=sha(full), approved_entries=len(approval['files']),
                samples=len(index['samples']), unique_geometry=len(geometries), geometry_files=4*len(geometries),
                geometry=geometries, original_files=checked, historical_raw_rebuilt=False,
                unavailable_capture_provenance=list(unavailable_capture_provenance.values()))


def audit_deployment():
    """Verify original approvals plus deterministic relocation; never re-sign them."""
    receipt = read(DEP / 'migration.json')
    for row in receipt['sources']:
        frozen = SNAP / 'sources' / row['path']
        assert sha(frozen) == row['sha256'], frozen
        target = DEP / row['path']
        assert target.read_text() == relocate(frozen.read_text()), target
    # Recorded immutable inputs were verified against the original approval,
    # not against hashes substituted into that approval after relocation.
    for name, digest in receipt['verification']['original_files'].items():
        assert sha(name) == digest, name
    assert sha(SOURCE / CP) == CP_SHA
    assert sha(SOURCE / 'on/results/scf-h1-on/latest.training.pth') == receipt['verification']['full_state_sha256']
    return dict(complete=True, source_files=len(receipt['sources']),
                approved_entries=receipt['verification']['approved_entries'], exclusions=[])


def link_readonly_assets(source=SOURCE, deployment=DEP):
    """Keep writable result directories local; only binary payloads are links.

    Do not expose the original results directory itself as a write destination.
    The bounded entrypoints always write to an explicit new output directory.
    """
    geometry=deployment/'on/geometry'
    if not geometry.exists():geometry.symlink_to(source/'on/geometry',target_is_directory=True)
    for name in ('results','evaluation'):
        target=deployment/'on'/name
        if target.is_symlink():target.unlink()
        target.mkdir(exist_ok=True)
        for path in (source/'on'/name).rglob('*'):
            if not path.is_file():continue
            out=target/path.relative_to(source/'on'/name)
            out.parent.mkdir(parents=True,exist_ok=True)
            if out.exists() or out.is_symlink():continue
            if path.suffix=='.pth':out.symlink_to(path)
            else:
                try:out.write_text(relocate(path.read_text()))
                except UnicodeDecodeError:shutil.copyfile(path,out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify-only', action='store_true')
    a = p.parse_args()
    verification = verify()
    if a.verify_only:
        print(json.dumps({k:v for k,v in verification.items() if k not in ('geometry','original_files')}, indent=2))
        return
    assert not DEP.exists() and not SNAP.exists(), 'Preserve existing migration artifacts'
    sources = sorted(set(SOURCE.glob('*.py')) | set((SOURCE / 'code').rglob('*.py')) |
                     set((SOURCE / 'on').glob('*.py')) | set((SOURCE / 'on/config').glob('*.json')) |
                     {SOURCE / name for name in ('canvas.json','status.json','on/geometry-index.json','on/audits/approved.json','audits/frozen.json')})
    rows = []
    for f in sources:
        rel = f.relative_to(SOURCE)
        frozen = SNAP / 'sources' / rel
        frozen.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, frozen)
        target = DEP / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(relocate(f.read_text()))
        rows.append(dict(path=str(rel), sha256=sha(f)))
    link_readonly_assets()
    (DEP / '.gitignore').write_text('/on/geometry\n/on/results\n/on/evaluation\n**/__pycache__/\n')
    write(SNAP / 'inventory.json', dict(source=str(SOURCE), sources=rows, verification=verification))
    write(DEP / 'migration.json', dict(sources=rows, mappings=mappings(), verification=verification,
          legacy_entrypoints='archival; use tools/accept_rtx4090_h1.py and tools/benchmark_rtx4090_h1.py'))
    print(json.dumps(audit_deployment(), indent=2))


if __name__ == '__main__':
    main()

"""Validate relocated source against immutable inventory and legacy approvals.

Legacy approval files and their hashes are never rewritten. The old H8-off
approval also names a deliberately excluded 2Slot experiment; those entries
are reported separately, rather than claiming that broad old audit passed.
"""
import hashlib
import json
from pathlib import Path
import re

REPO = Path(__file__).resolve().parents[1]
SNAP = REPO / 'research/migrations/selected_training_live_20261111'


def audit(deployment, approval=None):
    deployment = Path(deployment).resolve()
    report = json.loads((deployment / 'relocation-report.json').read_text())
    mapping = report['mappings']
    pattern = re.compile('|'.join(re.escape(s) for s in sorted(mapping, key=len, reverse=True)))
    inventory = json.loads((SNAP / 'inventory.json').read_text())
    indexed = {r['original']: r for r in inventory['files']}
    verified = []
    for row in inventory['files']:
        if row['category'] != 'source':
            continue
        frozen = SNAP / row['path']
        assert hashlib.sha256(frozen.read_bytes()).hexdigest() == row['sha256'], frozen
        expected = pattern.sub(lambda m: mapping[m.group()], frozen.read_text())
        target = deployment / row['original'].lstrip('/')
        assert target.read_text() == expected, f'Unreviewed deployment change: {target}'
        verified.append(row['original'])
    result = dict(source_files=len(verified), relocation_exact=True,
                  inventory_sha256=hashlib.sha256((SNAP / 'inventory.json').read_bytes()).hexdigest(),
                  legacy_approval_checked=False, excluded_legacy_entries=[])
    if approval is not None:
        path = Path(approval).resolve()
        original = '/' + str(path.relative_to(deployment))
        row = indexed[original]
        frozen = json.loads((SNAP / row['path']).read_text())
        assert frozen['complete']
        checked = 0
        entries = dict(frozen.get('files', {}))
        for name, expected in frozen.get('code', {}).items():
            entries[str(Path(original).parents[1] / name)] = expected
        for name, expected in entries.items():
            excluded_config = name.startswith('/data2/syq/stereo-oidn-official-six-20260919/config/') and Path(name).name in {
                'pa-on.json', 'pa-off.json', 'c-on.json', 'c-off.json'}
            if '/stereo-oidn-missing-off-20261101/2slot/' in name or excluded_config:
                result['excluded_legacy_entries'].append(name)
                continue
            assert name in indexed, f'Unresolved legacy approval dependency: {name}'
            assert indexed[name]['sha256'] == expected, f'Legacy approval conflict: {name}'
            checked += 1
        result.update(legacy_approval_checked=True, legacy_approval=str(path),
                      legacy_entries_checked=checked,
                      full_legacy_audit_available=not result['excluded_legacy_entries'])
    return result

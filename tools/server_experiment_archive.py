#!/usr/bin/env python3
"""Verify/list/export archived experiment source without executing old jobs."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import sys

DEFAULT_ARCHIVE = Path(__file__).resolve().parents[1] / 'research/server_experiments'

def inventory(root):
    return json.loads((root / 'inventory.json').read_text(encoding='utf-8'))

def checked_path(root, relative):
    p = root / relative
    if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'Unsafe inventory path: {relative}')
    return p

def verify(root):
    files = inventory(root)['files']
    for row in files:
        p = checked_path(root, row['path'])
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'Archive hash mismatch: {row["path"]}')
    return len(files)

def mappings(values):
    result = {}
    for item in values:
        old, sep, new = item.partition('=')
        if not sep or not old.startswith('/') or len(old.rstrip('/')) < 2 or not Path(new).is_absolute():
            raise ValueError('Use --map /absolute/old=/absolute/new; a root-wide mapping is forbidden')
        old, new = old.rstrip('/'), Path(new).as_posix().rstrip('/') or '/'
        if old in result: raise ValueError(f'Duplicate mapping: {old}')
        result[old] = new
    return result

def relocate(text, mapping):
    # One pass: a newly inserted destination is never remapped a second time.
    if not mapping: return text
    keys = sorted(mapping, key=len, reverse=True)
    pattern = re.compile('(?:' + '|'.join(re.escape(k) for k in keys) + r')(?=[/\s\x22\x27\\),;:]|$)')
    return pattern.sub(lambda m: mapping[m.group()], text)

def export(root, name, destination, mapping):
    verify(root)
    if destination.exists() or destination.is_symlink():
        raise ValueError('Destination must not exist; existing experiments are never overwritten')
    if destination.resolve().is_relative_to(root.resolve()):
        raise ValueError('Do not export inside the immutable source archive')
    prefix = f'snapshots/{name}/'
    rows = [r for r in inventory(root)['files'] if r['path'].startswith(prefix)]
    if not rows: raise ValueError(f'Unknown experiment {name}')
    # Reject malformed inventory before creating anything.
    for row in rows:
        checked_path(root, row['path'])
        rel = Path(row['path'][len(prefix):])
        if rel.is_absolute() or '..' in rel.parts: raise ValueError('Unsafe export path')
    destination.mkdir(parents=True, exist_ok=False)
    report = dict(experiment=name, mappings=mapping, files=[], unresolved_server_references=[],
                  runnable=False, note='Source export only. Configure dependencies/data/GPUs, run preflight and create new approvals; no old approval is trusted.')
    for row in rows:
        rel = row['path'][len(prefix):]
        text = relocate(checked_path(root, row['path']).read_text(encoding='utf-8'), mapping)
        p = destination / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding='utf-8', newline='\n')
        report['files'].append(dict(path=rel, original_sha256=row['sha256'],
                                   sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        if re.search(r'/data[123]/syq|GPU-[0-9a-f]{8}', text):
            report['unresolved_server_references'].append(rel)
    (destination / 'relocation-report.json').write_text(
        json.dumps(report, indent=2)+'\n', encoding='utf-8', newline='\n')
    return report

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, default=DEFAULT_ARCHIVE)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('verify'); sub.add_parser('list')
    e = sub.add_parser('export')
    e.add_argument('experiment'); e.add_argument('destination', type=Path)
    e.add_argument('--map', action='append', default=[])
    args = p.parse_args()
    if args.command == 'verify':
        print(json.dumps(dict(verified_files=verify(args.archive))))
    elif args.command == 'list':
        groups = {}
        for row in inventory(args.archive)['files']:
            _, name, rel = row['path'].split('/', 2)
            g = groups.setdefault(name, dict(files=0, entrypoints=[]))
            g['files'] += 1
            if rel.endswith('.py') and any(w in Path(rel).name for w in ('train','evaluate','preflight','benchmark')):
                g['entrypoints'].append(rel)
        print(json.dumps(groups, indent=2))
    else:
        result = export(args.archive, args.experiment, args.destination, mappings(args.map))
        print(json.dumps(dict(files=len(result['files']), runnable=False,
              remaining_server_references=len(result['unresolved_server_references']),
              report=str(args.destination/'relocation-report.json')), indent=2))

if __name__ == '__main__':
    try: main()
    except (ValueError, OSError, KeyError) as exc:
        print(str(exc), file=sys.stderr); sys.exit(1)

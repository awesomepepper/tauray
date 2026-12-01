"""Make space for seven-scene quality jobs by moving committed, immutable files."""
import fcntl
import json
import os
import re
import shutil
import stat
import subprocess
import time
import traceback
from pathlib import Path

from capture_storage import identical

QUEUE = Path('/ssd9/syq/vr-quality-seven-scenes-20261118')
KITCHEN = Path('/ssd8/syq/vr-quality-v2-20261116')
STATE = Path('/ssd7/syq') / QUEUE.name / 'storage-monitor'
GIB = 2**30
LOW, HIGH, COLD_RESERVE = 22*GIB, 30*GIB, 2*GIB
TRAJECTORIES = ('static', 'lateral', 'turn_stop', 'lateral_paired_return')


def read(path):
    return json.loads(path.read_text())


def disks():
    writable, unavailable = {}, []
    for root in sorted(Path('/').glob('ssd[0-9]*')):
        if not re.fullmatch(r'ssd\d+', root.name) or not root.is_mount():
            continue
        dest = root/'syq'
        try:
            dest.mkdir(exist_ok=True)
            if dest.is_symlink() or not dest.is_dir() or not os.access(dest, os.W_OK | os.X_OK):
                raise PermissionError(str(dest))
            device = root.stat().st_dev
            if device == dest.stat().st_dev:
                writable.setdefault(device, root)
        except OSError:
            unavailable.append(str(root))
    return writable, unavailable


def scenes():
    outputs = [KITCHEN]
    for marker in sorted((QUEUE/'locations').glob('*.json')):
        info = read(marker)
        if 'previous_output' in info:
            outputs.append(Path(info['previous_output']))
        outputs.append(Path(info['output']))
    return outputs


def disk_of(path):
    # Some future trajectory directories have not been created yet.
    resolved = path.resolve()
    return Path('/', resolved.parts[1])


def working_disks(outputs, roots):
    active = {disk_of(QUEUE)}
    for out in outputs:
        if (out/'summary.json').is_file():
            continue
        for name in ('', 'reference', 'adaptive-reference', 'metrics-adaptive', 'video-metrics-adaptive'):
            active.add(disk_of(out/name))
        for t in TRAJECTORIES:
            for name in ('capture', 'predictions'):
                folder = out/name/t
                if not all((folder/m/'complete.json').is_file() for m in ('h16-lsd-on','mono-ft-off')):
                    active.add(disk_of(folder))
    for root in roots:
        if any((root/'syq'/QUEUE.name/'archives').glob('*.partial')):
            active.add(root)
    return active


def candidates(outputs):
    # Predictions with the renderer/inference completion marker are read-only even
    # if reference validation in the same scene is still running.
    ordered = sorted(outputs, key=lambda o: not (o/'summary.json').is_file())
    for out in ordered:
        for marker in sorted((out/'predictions').glob('*/*/complete.json')):
            if read(marker).get('complete'):
                yield from sorted(marker.parent.glob('[0-9]*.npy'))
    for out in ordered:
        if not (out/'summary.json').is_file():
            continue
        # Compaction can still unlink intermediate references after scoring.
        if not (out/'scratch-released.json').is_file() and out != KITCHEN:
            continue
        for section in ('adaptive-reference', 'reference'):
            for marker in (out/section).rglob('complete.json'):
                for name in ('mean.npy','split0.npy','split1.npy'):
                    yield marker.parent/name
        receipt = out/'capture-archive.json'
        if receipt.is_file():
            record = read(receipt)
            archive = Path(record['path']).resolve()
            if record.get('verified_against_capture') and archive.is_file() and archive.stat().st_size == record['size']:
                yield archive


def sync_directory(directory):
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def relocate(source, dest):
    # Deterministic staging names also permit recovery after process interruption.
    before = source.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name('.'+dest.name+'.partial')
    alias = source.with_name('.'+source.name+'.storage-link')
    if os.path.lexists(dest) and (dest.is_symlink() or not dest.is_file()):
        raise RuntimeError(f'Unexpected destination: {dest}')
    if not dest.exists():
        try:
            shutil.copy2(source, partial)
            with partial.open('rb') as handle:
                os.fsync(handle.fileno())
            if not identical(source, partial):
                raise IOError(f'Copy differs: {source}')
            os.link(partial, dest)
        finally:
            partial.unlink(missing_ok=True)
    elif not identical(source, dest):
        raise IOError(f'Previous copy differs: {dest}')
    if partial.exists() and partial.samefile(dest):
        partial.unlink()
    sync_directory(dest.parent)
    after = source.lstat()
    if (before.st_ino,before.st_size,before.st_mtime_ns) != (after.st_ino,after.st_size,after.st_mtime_ns):
        raise RuntimeError(f'Source changed: {source}')
    if os.path.lexists(alias):
        if not alias.is_symlink() or alias.readlink() != dest:
            raise RuntimeError(f'Unexpected temporary link: {alias}')
        alias.unlink()
    alias.symlink_to(dest)
    os.replace(alias, source)
    sync_directory(source.parent)
    if not source.samefile(dest):
        raise IOError(f'Redirect failed: {source}')
    return before.st_blocks*512


def free(root):
    return shutil.disk_usage(root).free


def make_room(source_disk, roots, targets_free, outputs):
    moved = 0
    for item in candidates(outputs):
        if item.is_symlink() or not item.is_file():
            continue
        source = item.resolve()
        if disk_of(source) != source_disk or not source.is_relative_to(source_disk/'syq'):
            continue
        info = source.stat()
        if info.st_nlink != 1 or info.st_blocks == 0:
            continue
        targets = []
        for root in roots:
            if root == source_disk:
                continue
            dest = root/'syq'/QUEUE.name/'storage-offload'/source_disk.name/source.relative_to(source_disk/'syq')
            # Prefer any verified or interrupted copy of this same file.
            partial = dest.with_name('.'+dest.name+'.partial')
            staged = partial.stat().st_blocks*512 if partial.is_file() else 0
            need = 0 if dest.is_file() else max(0, info.st_size - staged)
            budget = free(root) - targets_free.get(root, COLD_RESERVE)
            if budget >= need:
                targets.append(((dest.is_file() or staged>0, root not in targets_free, budget), dest))
        if not targets:
            continue
        dest = max(targets, key=lambda t:t[0])[1]
        copied = relocate(source, dest)
        if copied:
            with (STATE/'moves.jsonl').open('a') as log:
                print(json.dumps(dict(unix=time.time(),source=str(source),destination=str(dest),bytes=copied)),file=log)
            moved += copied
        if free(source_disk) >= targets_free[source_disk] or moved >= GIB:
            break
    return moved


def write_status(**fields):
    tmp = STATE/'status.tmp'
    tmp.write_text(json.dumps(dict(unix=time.time(),**fields),indent=2)+'\n')
    tmp.replace(STATE/'status.json')


def ensure_running():
    if (QUEUE/'complete.json').exists():
        return
    name = 'vr-seven-storage-monitor'
    if subprocess.run(['tmux','has-session','-t','='+name], capture_output=True).returncode == 0:
        return
    STATE.mkdir(parents=True, exist_ok=True)
    # An unexpected process exit retries without interrupting GPU work.
    # A successful exit means the seven-scene queue published its final report.
    command = 'until /usr/bin/python3 -u "$1" >> "$2" 2>&1; do sleep 30; done'
    result = subprocess.run(['tmux','new-session','-d','-s',name,'sh','-c',command,
                             'storage-monitor',str(Path(__file__).resolve()),str(STATE/'worker.log')],
                            capture_output=True,text=True)
    if result.returncode and subprocess.run(['tmux','has-session','-t','='+name],capture_output=True).returncode:
        raise RuntimeError(result.stderr)


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE/'worker.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pressure = set()
        while True:
            try:
                if (QUEUE/'complete.json').exists() and read(QUEUE/'complete.json').get('complete'):
                    write_status(phase='seven_scenes_complete')
                    return
                devices, unavailable = disks()
                roots = list(devices.values())
                outputs = scenes()
                active = working_disks(outputs, roots)
                targets_free = {r:HIGH for r in active}
                archive_needs = {}
                for marker in (STATE/'archive-space').glob('*.json'):
                    try:
                        request = read(marker)
                    except FileNotFoundError:
                        continue
                    disk = Path(request['disk'])
                    if disk in roots:
                        archive_needs[disk] = max(archive_needs.get(disk,0), request['bytes'])
                        targets_free[disk] = max(HIGH, archive_needs[disk])
                pressure = {r for r in roots if r in targets_free and
                            (free(r)<max(LOW,archive_needs.get(r,0)) or
                             (r in pressure and free(r)<targets_free[r]))}
                moved = 0
                blocked = []
                for root in sorted(pressure, key=free):
                    if free(root) >= targets_free[root]:
                        continue
                    n = make_room(root, roots, targets_free, outputs)
                    moved += n
                    if not n and free(root)<targets_free[root]:
                        blocked.append(str(root))
                write_status(phase='waiting_for_capacity' if blocked else ('moving' if moved else 'watching'),
                             active=sorted(map(str,active)),free_gib={str(r):round(free(r)/GIB,2) for r in roots},
                             unavailable=unavailable,pressure=sorted(map(str,pressure)),blocked=blocked,
                             moved_bytes_this_pass=moved)
                time.sleep(1 if moved else 30)
            except Exception as exc:
                traceback.print_exc()
                write_status(phase='retrying',error=str(exc))
                time.sleep(30)


if __name__ == '__main__':
    main()

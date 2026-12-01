"""Keep checkpoint paths stable while moving the result tree between SSDs."""
import errno
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

RESULT = Path(__file__).resolve().parent / 'results'
SPACE_ERRORS = (errno.ENOSPC, errno.EDQUOT)
# Estimated peak bytes for weights, latest full state, and a history copy.
SAVE_BYTES = 64 * 1024**2


def digest(stream):
    checksum = hashlib.sha256()
    for block in iter(lambda: stream.read(2**20), b''):
        checksum.update(block)
    return checksum.digest()


def relocate(required, force=False):
    source = RESULT.resolve(strict=True)
    if not force and shutil.disk_usage(source).free >= required:
        return False
    sources = list(source.rglob('*'))
    size = sum(p.stat().st_size for p in sources if p.is_file())
    candidates = []
    for mount in Path('/').glob('ssd[0-9]*'):
        user = mount / 'syq'
        if mount.is_mount() and user.is_dir() and os.access(user, os.W_OK):
            if user.stat().st_dev != source.stat().st_dev:
                free = shutil.disk_usage(user).free
                if free >= size + required:
                    candidates.append((free, user))
    for _, user in sorted(candidates, reverse=True):
        dest = None
        try:
            dest = Path(tempfile.mkdtemp(prefix='scf-h4-pt-results-20261130-', dir=user))
            shutil.copytree(source, dest, dirs_exist_ok=True)
            for p in sources:
                if p.is_file():
                    with p.open('rb') as a, (dest / p.relative_to(source)).open('rb') as b:
                        if digest(a) != digest(b):
                            raise OSError('checkpoint copy checksum mismatch')
            link = RESULT.with_name('results.link-' + str(os.getpid()))
            link.unlink(missing_ok=True)
            link.symlink_to(dest, target_is_directory=True)
            link.replace(RESULT)
        except OSError as exc:
            print('Could not relocate to', user, exc, flush=True)
            if dest is not None:
                shutil.rmtree(dest, ignore_errors=True)
            continue
        print('Moved checkpoint storage:', source, '->', dest, flush=True)
        shutil.rmtree(source, ignore_errors=True)
        return True
    return False


def write_with_fallback(fn, path, value):
    try:
        return fn(path, value)
    except (OSError, RuntimeError) as exc:
        if RESULT not in Path(path).parents:
            raise
        storage_error = (getattr(exc, 'errno', None) in SPACE_ERRORS or
                         'file write failed' in str(exc) or shutil.disk_usage(RESULT).free < SAVE_BYTES)
        if not storage_error or not relocate(SAVE_BYTES, force=True):
            raise
        return fn(path, value)

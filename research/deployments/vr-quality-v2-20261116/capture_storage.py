"""Store byte-identical completed capture AOVs once per scene and filesystem."""
import fcntl
import os
from pathlib import Path
import tempfile


def identical(a, b):
    with a.open('rb') as left, b.open('rb') as right:
        while True:
            chunk = left.read(2**20)
            if chunk != right.read(2**20):
                return False
            if not chunk:
                return True


def deduplicate(out):
    out = Path(out)
    saved = 0
    linked = 0
    # Finished captures are immutable. Hold the same lock during archival.
    with (out / 'capture-storage.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        candidates = {}
        for marker in sorted((out / 'capture').glob('*/*/complete.json')):
            for file in sorted((marker.parent / 'capture').glob('*/*/*')):
                if file.suffix not in ('.exr', '.u32') or file.is_symlink():
                    continue
                st = file.stat()
                with file.open('rb') as stream:
                    sample = [stream.read(512)]
                    for offset in (st.st_size // 2, max(0, st.st_size - 512)):
                        stream.seek(offset)
                        sample.append(stream.read(512))
                key = (st.st_dev, st.st_size, file.parent.name, *sample)
                pool = candidates.setdefault(key, [])
                for src in pool:
                    if src.samefile(file):
                        break
                    if not identical(src, file):
                        continue
                    with tempfile.TemporaryDirectory(dir=file.parent) as tmp:
                        link = Path(tmp) / 'verified'
                        os.link(src, link)
                        os.replace(link, file)
                    linked += 1
                    if st.st_nlink == 1:
                        saved += st.st_blocks * 512
                    break
                else:
                    pool.append(file)
    return linked, saved


if __name__ == '__main__':
    import sys
    for path in sys.argv[1:]:
        print(path, deduplicate(path), flush=True)

"""User-requested pause: preserve exact complete-epoch state; disable only own cron."""
import os, json, time, signal, fcntl, shutil, hashlib, subprocess
from pathlib import Path
import torch

P = Path(__file__).resolve().parent
OUT = P/'audits/paused-for-warp-concat-20261010'
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p, value):
    tmp = p.with_name(p.name+'.pause.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n'); tmp.replace(p)

def main():
    lock = (P/'controller.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX)
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'pause.json').exists()
    jobs = {}
    for name in ('pa-vw-off', 'pa-vw-on'):
        job = json.loads((P/f'jobs/train-{name}.json').read_text())
        raw = Path(f"/proc/{job['pid']}/cmdline").read_bytes()
        assert str(P/'controller.py').encode() in raw and ('train:'+name).encode() in raw and b'worker' in raw
        jobs[name] = job
    processes = {}
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit(): continue
        try:
            f = (proc/'stat').read_text().rsplit(')', 1)[1].split()
            processes[int(proc.name)] = (int(f[1]), int(f[2]))
        except (OSError, ValueError): pass
    owned = {j['pid'] for j in jobs.values()}
    while True:
        expanded = owned | {pid for pid, (parent, _) in processes.items() if parent in owned}
        if expanded == owned: break
        owned = expanded
    groups = sorted({processes[pid][1] for pid in owned})
    for group in groups:
        assert {pid for pid, (_, pg) in processes.items() if pg == group} <= owned
    before = subprocess.check_output(['crontab', '-l'], text=True)
    lines = before.splitlines()
    targets = [i for i, line in enumerate(lines) if line.strip() and not line.lstrip().startswith('#') and line.endswith('# pa-ablation-20261007')]
    assert len(targets) <= 1
    if targets:
        assert not (OUT/'crontab-before.txt').exists()
        (OUT/'crontab-before.txt').write_text(before)
        lines[targets[0]] = '# PAUSED for warp-concat plan 20261010: '+lines[targets[0]]
    else:
        assert (OUT/'crontab-before.txt').exists()
        assert any(line.startswith('# PAUSED for warp-concat plan 20261010: ') and line.endswith('# pa-ablation-20261007') for line in lines)
    after = '\n'.join(lines)+'\n'
    subprocess.run(['crontab', '-'], input=after, text=True, check=True)
    (OUT/'crontab-after.txt').write_text(after)
    stopped = []
    try:
        for group in groups: os.killpg(group, signal.SIGSTOP); stopped.append(group)
        time.sleep(1)
        records = {}
        for name, job in jobs.items():
            src = P/f'results/{name}/latest.training.pth'
            state = torch.load(src, map_location='cpu', weights_only=True)
            assert 0 < state['epoch'] < 2000 and state['config']['epochs'] == 2000
            assert name in str(state['checkpoint']['path'])
            assert all(k in state for k in ('optimizer', 'scheduler', 'scaler', 'cpu_rng', 'cuda_rng'))
            assert digest(state['checkpoint']['path']) == state['checkpoint']['sha256']
            dst = OUT/f"{name}-epoch-{state['epoch']:04d}.training.pth"
            shutil.copy2(src, dst); assert digest(src) == digest(dst)
            records[name] = dict(epoch=state['epoch'], full_checkpoint=str(dst), sha256=digest(dst), checkpoint=state['checkpoint'])
            for rel in (f'jobs/train-{name}.json', f'results/{name}/status.json'):
                target = OUT/rel; target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(P/rel, target)
        shutil.copy2(P/'queue-status.json', OUT/'queue-status-before.json')
        write(OUT/'checkpoint-audit.json', records)
        for group in groups: os.killpg(group, signal.SIGTERM)
        for group in groups: os.killpg(group, signal.SIGCONT)
        stopped = []
        time.sleep(2)
        for pid in owned:
            stat = Path(f'/proc/{pid}/stat')
            assert not stat.exists() or stat.read_text().rsplit(')', 1)[1].split()[0] == 'Z', f'Process still alive: {pid}'
        for name, job in jobs.items():
            job.update(stage='paused', paused_epoch=records[name]['epoch'], paused_unix=time.time())
            write(P/f'jobs/train-{name}.json', job)
            sp = P/f'results/{name}/status.json'; status = json.loads(sp.read_text())
            status.update(stage='paused', paused_unix=time.time(), recoverable_epoch=records[name]['epoch'])
            write(sp, status)
        record = dict(stage='paused', reason='User requested warp-before-concat design review', auto_resume=False,
                      unix=time.time(), pids=sorted(owned), groups=groups, models=records)
        write(OUT/'pause.json', record); write(P/'queue-status.json', record)
        print(json.dumps(record, indent=2))
    finally:
        for group in stopped:
            try: os.killpg(group, signal.SIGCONT)
            except ProcessLookupError: pass

if __name__ == '__main__': main()

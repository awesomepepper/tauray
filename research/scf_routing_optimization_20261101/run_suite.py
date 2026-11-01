"""Serial GPU measurements: no simultaneous quality/performance workers."""
import os, sys, subprocess, json, time
from pathlib import Path
P = Path(__file__).resolve().parent
scenes = ('kitchen','bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room')
for scene in scenes:
    for pose in ('p00','p08'):
        target = P / f'quality-{scene}-{pose}-g1.json'
        if target.exists():
            data = json.loads(target.read_text())
            if all(v['quality_pass'] for v in data['variants'].values()):
                print('existing',scene,pose,flush=True)
                continue
        print('start',scene,pose,time.time(),flush=True)
        with (P / f'log-{scene}-{pose}.txt').open('w') as log:
            subprocess.run([sys.executable,str(P/'screen.py'),'--scene',scene,'--pose',pose],stdout=log,stderr=subprocess.STDOUT,check=True)
        data = json.loads(target.read_text())
        assert all(v['quality_pass'] for v in data['variants'].values()),target
        print('PASS',scene,pose,{k:round(v['timing']['median'],3) for k,v in data['variants'].items()},flush=True)
print('COMPLETE',flush=True)

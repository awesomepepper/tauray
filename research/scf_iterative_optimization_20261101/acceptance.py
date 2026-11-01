import live
from pathlib import Path
assert Path('/data2/syq/stereo-oidn-scf-h8-localskip-direct-20261101/PAUSE_AFTER_EPOCH').exists()
# Complete the missing baseline with the safer GPU-midpoint quality comparison.
live.task('living-room','p08','before','v4','libvisibility_v4.so','live_final_worker.py')
live.task('living-room','p08','after','hybrid','libvisibility_v4.so','live_final_worker.py')
for scene in ('kitchen','bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room'):
    for pose in ('p00','p08'):
        live.task(scene,pose,'after','hybrid','libvisibility_v4.so','live_final_worker.py')
print('ACCEPTANCE COMPLETE',flush=True)

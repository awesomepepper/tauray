import json,subprocess,time
from pathlib import Path
P=Path(__file__).resolve().parent
T=Path('/data2/syq/stereo-oidn-scf-h8-localskip-direct-20261101')
def read(p):return json.loads(p.read_text())
def main():
 before=read(P/'training-paused.json')['status'];root=T/'on/results/scf-h8-local-direct-on'
 s=read(root/'status.json');assert s['epoch']>before['epoch'],s['epoch']
 attempt=max((root/'attempts').iterdir(),key=lambda p:int(p.name));resume=read(attempt/'resume.json')
 assert resume['epoch']==before['epoch'] and resume['optimizer_scheduler_scaler_exact'] and resume['ranks_rng_restored']==2,resume
 assert s['world_size']==2 and len(s['ranks'])==2 and len({r['model_sha256'] for r in s['ranks']})==1
 assert s['amp_skips']==before['amp_skips'],(before['amp_skips'],s['amp_skips'])
 assert not (T/'PAUSE_AFTER_EPOCH').exists()
 out=dict(verified=True,unix=time.time(),status=s,resume=resume,attempt=str(attempt),
  restored_from_epoch=before['epoch'],historical_amp_skips=before['amp_skips'],new_amp_skips=s['amp_skips']-before['amp_skips'],
  tmux='scf-h8-local-direct-20261101',launch='exec env PYTHONDONTWRITEBYTECODE=1 /data3/syq/mono-oidn-official-20260918/env/bin/python -u workflow.py >> logs/worker.log 2>&1',
  gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,utilization.gpu,memory.used','--format=csv,noheader'],text=True),
  processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory,gpu_uuid','--format=csv,noheader'],text=True),
  h1_pause_untouched=Path('/data3/syq/stereo-oidn-scf-h1-20261027/PAUSE_AFTER_EPOCH').exists())
 (P/'training-resumed.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()

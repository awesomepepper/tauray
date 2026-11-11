"""Disjoint quality shards, strict process-exit barrier before any timing."""
import os,json,time,signal,subprocess,math
from pathlib import Path
P=Path(__file__).resolve().parent
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
GPUS=['GPU-9b007ef7-fb93-d395-3913-b87617b626b3','GPU-8042e5e1-c09e-fb70-fa5f-60b7905fb625']
METHODS={'noisy','rt-balanced','rt-high','mono-ft','high-ft','scf-original','scf-h2-wide','scf-h4-wide'}
def read(p):return json.loads(p.read_text())
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def validate(row,sample):
    assert row['sample']==sample['id'] and row['scene']==sample['scene']
    assert set(row['results'])==METHODS
    for result in row['results'].values():
        assert len(result)==2 and {r['eye'] for r in result}=={0,1}
        assert all(math.isfinite(r[k]) for r in result for k in ('hdr_rmse','psnr','ssim'))
def run_quality_dual():
    protocol=read(P/'quality/protocol.json');expected=[];pending=[];preserved=[]
    for layer in ('kitchen','oldnoise','newnoise','newpose'):
        samples=read(Path(protocol['manifests'][layer]['path']))['samples']
        for i,s in enumerate(samples):
            dest=P/'quality'/layer/f'{i:03d}.json'
            record=dict(layer=layer,index=i,sample=s['id'])
            expected.append((dest,s))
            if dest.exists():validate(read(dest),s);preserved.append(record)
            else:pending.append(record)
    assert len(expected)==104 and len({s['id'] for _,s in expected})==104
    if (P/'quality/complete.json').exists():
        assert not pending and read(P/'quality/complete.json')['complete'];return
    if (P/'quality/adopt-workers.json').exists():
        from quality_adopt import finish_existing
        finish_existing(expected)
        return
    plan=dict(gpus=GPUS,preserved=preserved,shards={str(rank):pending[rank::2] for rank in range(2)},unix=time.time())
    assert not ({r['sample'] for r in plan['shards']['0']} & {r['sample'] for r in plan['shards']['1']})
    write(P/'quality/dual-plan.json',plan)
    processes=[];logs=[]
    try:
        for rank,gpu in enumerate(GPUS):
            log=(P/f'quality-gpu{rank}.log').open('a');logs.append(log)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu)
            proc=subprocess.Popen([PY,str(P/'quality_run.py'),'--shard',str(rank)],cwd=P,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            processes.append(proc)
        while True:
            codes=[p.poll() for p in processes]
            counts=[len(list((P/'quality'/layer).glob('[0-9]*.json'))) for layer in ('kitchen','oldnoise','newnoise','newpose')]
            write(P/'status.json',dict(stage='quality_dual_gpu',completed=sum(counts),total=104,workers=[dict(shard=i,pid=p.pid,gpu=GPUS[i],returncode=codes[i]) for i,p in enumerate(processes)],unix=time.time(),pid=os.getpid()))
            assert all(code in (None,0) for code in codes),('quality shard failed',codes)
            if all(code==0 for code in codes):break
            time.sleep(3)
        # No performance process may be launched before BOTH worker processes exit.
        reports=[read(P/f'quality/shards/{i}-complete.json') for i in range(2)]
        for i,r in enumerate(reports):
            assert r['complete'] and r['assigned']==plan['shards'][str(i)] and r['gpu']==GPUS[i]
        for dest,s in expected:validate(read(dest),s)
        assert sum(len(list((P/'quality'/layer).glob('[0-9][0-9][0-9].json'))) for layer in ('kitchen','oldnoise','newnoise','newpose'))==104
        write(P/'quality/dual-barrier.json',dict(complete=True,workers=[dict(pid=p.pid,returncode=p.returncode,gpu=GPUS[i]) for i,p in enumerate(processes)],quality_rows=104,unix=time.time()))
        write(P/'quality/complete.json',dict(complete=True,total=104,preserved=len(preserved),shard_reports=reports,barrier=str(P/'quality/dual-barrier.json'),unix=time.time()))
    finally:
        # On any failure, stop quality workers before the outer runner restores training.
        for p in processes:
            if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
        for p in processes:
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=30)
        for log in logs:log.close()
if __name__=='__main__':run_quality_dual()

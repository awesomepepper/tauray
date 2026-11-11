import hashlib,json,math,statistics,time
from pathlib import Path
P=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    assert read(P/'status.json')['stage']=='complete'
    assert read(P/'preflight-audit.json')['complete'] and read(P/'quality-audit.json')['complete']
    for path,h in read(P/'sources.json').items():assert sha(path)==h,path
    cp={};jitter={};frames=0
    for task in read(P/'tasks.json'):
        d=P/'live'/task['name'];assert read(d/'complete.json')['complete']
        f=[json.loads(l) for l in (d/'frame-timing.jsonl').read_text().splitlines()]
        assert len(f)==46 and [r['frame'] for r in f]==list(range(46))
        a=[r['completed_frame_ms'] for r in f[16:]];frames+=len(a)
        assert all(math.isfinite(v) and v>0 for v in a)
        median=statistics.median(a);jitter[task['name']]=dict(median=median,max=max(a),max_over_median=max(a)/median)
        if task['method']!='none':
            w=[json.loads(l) for l in (d/'worker.jsonl').read_text().splitlines()];assert len(w)==46
            assert all(math.isfinite(v) for r in w for k,v in r.items())
            m=read(d/'worker-meta.json');assert m['method']==task['method']
            if task['method'].startswith('rt-'):
                assert m['denoiser']['version']==20501 and m['denoiser']['quality']==task['method']
                assert m['denoiser']['hdr'] and m['denoiser']['cleanAux']
            else:
                cp.setdefault(task['method'],m['denoiser']['sha256'])
                assert m['denoiser']['sha256']==cp[task['method']]
            assert bytes(m['vulkan']['uuid']).hex()=='9b007ef7fb93d3953913b87617b626b3'
    assert frames==2100
    telemetry=[json.loads(l) for l in (P/'telemetry.jsonl').read_text().splitlines()]
    gpu1=[line for r in telemetry for line in r['before'].splitlines() if line.split(',')[0].strip()=='1']
    assert len(gpu1)==70 and all(int(line.split(',')[2].strip().split()[0])==0 for line in gpu1)
    (P/'final-audit.json').write_text(json.dumps(dict(complete=True,measured_frames=frames,quality_pairs=104,
        tasks=70,source_hashes_unchanged=True,checkpoints=cp,gpu1_idle_before_each_run=True,jitter=jitter,unix=time.time()),indent=2)+'\n')
    print('AUDIT OK',frames,'measured frames; worst max/median:',max(v['max_over_median'] for v in jitter.values()))
if __name__=='__main__':main()

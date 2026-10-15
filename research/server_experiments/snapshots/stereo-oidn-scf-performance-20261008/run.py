"""Sequential exclusive-GPU run; never resumes training automatically."""
import os,sys,json,time,subprocess,random,statistics,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
UUID='GPU-9b007ef7-fb93-d395-3913-b87617b626b3'
NAMES=['official-weight','mono-ft-on','pa-on','c-on','scf-on']
def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
def main():
    assert not (P/'results.json').exists()
    for name in ('logs','tmp','cache'): (P/name).mkdir(exist_ok=True)
    jobs=[(n,f) for n in NAMES for f in ('nchw','channels_last')];random.Random(20261008).shuffle(jobs)
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=UUID,PYTHONDONTWRITEBYTECODE='1',NUMPY_MADVISE_HUGEPAGE='0',
        OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',TMPDIR=str(P/'tmp'),XDG_CACHE_HOME=str(P/'cache'))
    write(P/'plan.json',dict(jobs=jobs,gpu_uuid=UUID,samples=[0,16,30],repeats=30,warmups=12,
        script_sha256=hashlib.sha256((P/'benchmark.py').read_bytes()).hexdigest(),auto_resume_training=False,unix=time.time()))
    for i,(name,layout) in enumerate(jobs):
        result=P/'controlled'/f'{name}-{layout}'/'complete.json'
        if result.exists():continue
        cmd=[PY,str(P/'benchmark.py'),'--model',name,'--layout',layout,'--tag','controlled']
        write(P/'status.json',dict(stage='running',job=i+1,total=len(jobs),model=name,layout=layout,pid=os.getpid(),command=cmd,unix=time.time()))
        with (P/'logs'/f'{name}-{layout}.log').open('a') as log:rc=subprocess.call(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        if rc!=0:
            write(P/'status.json',dict(stage='blocked',model=name,layout=layout,returncode=rc,unix=time.time()));raise SystemExit(rc)
    results={}
    for name in NAMES:
        results[name]={}
        for layout in ('nchw','channels_last'):
            data=json.loads((P/'controlled'/f'{name}-{layout}'/'complete.json').read_text());assert data['complete']
            result={}
            for scope in ('core','pipeline'):
                result[scope]={}
                for mode in ('eager','graph'):
                    values=[v for row in data['rows'] for v in row['timings'][scope][mode]['gpu_ms']]
                    walls=[v for row in data['rows'] for v in row['timings'][scope][mode]['wall_ms']]
                    ordered=sorted(values)
                    result[scope][mode]=dict(median_ms=statistics.median(values),p95_ms=ordered[int(.95*(len(ordered)-1))],
                        min_ms=min(values),max_ms=max(values),n=len(values),wall_median_ms=statistics.median(walls),
                        sample_medians=[r['timings'][scope][mode]['gpu']['median_ms'] for r in data['rows']])
            result['max_quality_psnr_delta']=max(abs(r['psnr']-r['reference_psnr']) for r in data['rows'])
            if name in ('pa-on','c-on'):
                result['geometry_pyramid_median_ms']=statistics.median(v for r in data['rows'] for v in r['geometry_pyramid']['gpu_ms'])
            results[name][layout]=result
    write(P/'results.json',dict(complete=True,results=results,unix=time.time()))
    lines=['Controlled single RTX A6000 benchmark; ms per stereo pair (1680x1760 per eye).',
           'FP16 convolution, FP32 geometric transfer. CUDA Events, 3 kitchen poses, 30 repeats per pose.',
           'Core: prepared PU input + prepared geometry -> PU output. Pipeline: GPU raw inputs + provided exposure/geometry -> HDR output.',
           'Excludes geometry generation, CPU exposure, I/O/transfers. CUDA Graph is replay, not kernel fusion/native RT.',
           'Training remains PAUSED at epoch1616.','',
           '| Model | NCHW core eager | NCHW core graph | CL core eager | CL core graph | CL pipeline graph | CL pipeline p95 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for n in NAMES:
        r=results[n];a=r['nchw'];b=r['channels_last']
        vals=[a['core']['eager']['median_ms'],a['core']['graph']['median_ms'],b['core']['eager']['median_ms'],b['core']['graph']['median_ms'],b['pipeline']['graph']['median_ms'],b['pipeline']['graph']['p95_ms']]
        lines.append('| '+n+' | '+' | '.join(f'{x:.3f}' for x in vals)+' |')
    (P/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    write(P/'status.json',dict(stage='complete',jobs=len(jobs),report=str(P/'RESULTS.txt'),auto_resume_training=False,unix=time.time()))
    print('\n'.join(lines),flush=True)
if __name__=='__main__':main()

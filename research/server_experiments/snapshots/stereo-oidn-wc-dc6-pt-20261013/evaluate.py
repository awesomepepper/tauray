"""PT-only fixed-final evaluation, identical samples and numerical metric implementation."""
from common import *
import importlib.util,statistics
RR=PT/'continuation-ddp-20260926'
SPOT=PT/'three-layer-spot-20260927'
spec=importlib.util.spec_from_file_location('frozen_pt_metrics',RR/'evaluate_pt.py')
ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
def cohort(layer):
    if layer=='kitchen':
        return read(PT/'config/test.json')['samples'],{s['name']:s for s in read(PT/'plan.json')['states']},ev.INPUTS,RR/'evaluation'
    p=read(SPOT/'plan.json')
    return p['cohorts'][layer],p['states'],pt.DATA/'three-layer-spot-20260927/inputs'/layer,SPOT/'evaluation'/layer
def aggregate(rows):
    eyes=[v for r in rows for v in r['metrics']]
    return dict(**{k:statistics.mean(v[k] for v in eyes) for k in ('hdr_rmse','srgb_psnr','srgb_ssim')},
        pairs=len(rows),eye_images=len(eyes),hdr_rmse_global=math.sqrt(statistics.mean(v['hdr_mse'] for v in eyes)))
def main(layer,name,smoke=False):
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True
    ev.verify()
    if not smoke:audit()
    cfg=read(OUT/'config'/f'{name}.json');kind=cfg['kind']
    status=read(OUT/('smoke' if smoke else 'results')/name/'status.json')
    cp=Path(status['checkpoint']);assert sha(cp)==status['checkpoint_sha256']
    saved=torch.load(cp,map_location='cpu',weights_only=True)
    assert saved['config']==cfg and saved['smoke']==smoke
    if not smoke:assert status['stage']=='complete' and saved['epoch']==400
    net=Pair(kind);net.load_state_dict(saved['model_state'],strict=True)
    assert state_hash(net)==saved['model_sha256']
    net=net.cuda().half().eval()
    samples,states,inputs,prior=cohort(layer)
    if smoke:samples=samples[:1]
    dest=OUT/('eval-smoke' if smoke else 'evaluation')/layer/name;dest.mkdir(parents=True,exist_ok=True)
    protocol=dict(checkpoint=record(cp),model_id=cfg['model_id'],python=sys.executable,metrics_source=record(RR/'evaluate_pt.py'),
        inference='FP16 full-frame, FP32 geometry, noisy-only shared exposure, official PU forward/inverse',
        aggregation='arithmetic mean per-eye HDR RMSE and official Hable exposure1 sRGB PSNR/SSIM; equal image weight',
        ids=[s['id'] for s in samples],smoke=smoke)
    if (dest/'protocol.json').exists():assert read(dest/'protocol.json')==protocol
    else:write(dest/'protocol.json',protocol)
    rows=[];verified=set()
    def authenticate(r):
        if r['path'] not in verified:
            assert sha(r['path'])==r['sha256'];verified.add(r['path'])
    with torch.inference_mode():
        for i,s in enumerate(samples):
            f=dest/'samples'/f'{i:03d}.json'
            if f.exists():
                row=read(f);assert row['sample']==s['id'] and row['checkpoint_sha256']==status['checkpoint_sha256'];rows.append(row);continue
            source=states[s['state']]['source'];meta=read(inputs/s['id']/'complete.json')
            assert meta['complete'] and meta['sample']==s and meta['exposure_source']=='new PT noisy only; no reference reads'
            authenticate(meta['input']);authenticate(source['static_archive'])
            x=torch.from_numpy(np.load(meta['input']['path'])).cuda().unsqueeze(0)
            with np.load(source['static_archive']['path']) as z:target=torch.from_numpy(z['target']).cuda().float()
            g={k:v[None].cuda().float() for k,v in load_geometry(s['state']).items()} if kind=='wc' else {}
            y=ev.infer(net,x,g,meta['exposure'])
            row=dict(sample=s['id'],scene=s['scene'],spp=s['spp'],slot=s['slot'],model=name,metrics=ev.metrics(y,target),
                checkpoint_sha256=status['checkpoint_sha256'],exposure=meta['exposure'])
            write(f,row);rows.append(row);del x,target,g,y
            write(dest/'status.json',dict(stage='testing',done=i+1,total=len(samples),unix=time.time()))
            print('TESTED',layer,name,i+1,len(samples),flush=True)
    # Authenticate and reuse unchanged baseline/PA/Mono rows; never mix different IDs.
    baseline=[]
    for gpu in (0,1):
        d=prior/f'gpu-{gpu}';done=read(d/'complete.json');assert done['complete'];authenticate(done['results'])
        baseline.extend(json.loads(l) for l in Path(done['results']['path']).read_text().splitlines())
    selected={s['id'] for s in samples};baseline=[r for r in baseline if r['sample'] in selected]
    assert {(r['sample'],r['model']) for r in baseline}=={(s,n) for s in selected for n in ev.NAMES}
    allrows=rows+baseline;names=ev.NAMES+[name]
    def groups(rs):return {n:aggregate([r for r in rs if r['model']==n]) for n in names}
    write(dest/'summary.json',dict(complete=True,checkpoint=record(cp),overall=groups(allrows),samples=sorted(selected),
        by_spp={str(s):groups([r for r in allrows if r['spp']==s]) for s in sorted({r['spp'] for r in allrows})},
        by_scene={scene:groups([r for r in allrows if r['sample'].startswith(scene+'-d1-')]) for scene in sorted({s['scene'] for s in samples})}))
if __name__=='__main__':main(sys.argv[1],sys.argv[2],smoke='--smoke' in sys.argv)


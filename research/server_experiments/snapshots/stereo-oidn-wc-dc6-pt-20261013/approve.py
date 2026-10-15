from common import *
def main():
    assert read(OUT/'audits/data.json')['complete'] and read(OUT/'audits/evaluation-data.json')['complete']
    # Verify the original architecture and geometry-index records against their original approval.
    for source in (WC,DC):
        original=read(source/'audits/approved.json');assert original['complete']
        for p,h in original['files'].items():assert sha(p)==h,p
    tests={}
    for kind in KINDS:
        a=read(OUT/'audits'/f'model-check-{kind}.json');assert a['complete'] and a['skipped']==0
        p=OUT/'smoke'/f'{kind}-pt';s=read(p/'status.json')
        assert s['stage']=='complete' and s['epoch']==4 and s['step']==4 and s['amp_skips']==0
        assert s['optimizer_updates']==[4]
        resumes=list(p.glob('attempts/*/resume.json'));assert len(resumes)==1
        r=read(resumes[0]);assert r['epoch']==2 and r['step']==2 and r['optimizer_scheduler_scaler_exact'] and r['rng_exact']
        assert read(OUT/'eval-smoke/oldnoise'/f'{kind}-pt'/'summary.json')['complete']
        tests[kind]=dict(status=record(p/'status.json'),resume=record(resumes[0]),official=record(OUT/'audits'/f'model-check-{kind}.json'))
    # Planned update schedule: exactly 2000 ticks in 48000 updates.
    parameter=torch.nn.Parameter(torch.ones(1));opt=torch.optim.Adam([parameter],lr=1)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=5e-5,total_steps=2000,pct_start=.15,anneal_strategy='cos',div_factor=25.,final_div_factor=1e4)
    for step in range(1,48001):
        parameter.grad=torch.zeros_like(parameter);opt.step()
        if step%24==0:sch.step()
    assert sch.last_epoch==2000 and int(opt.state[parameter]['step'])==48000
    files={}
    for p in list(OUT.glob('*.py'))+list((OUT/'code').glob('*.py'))+list((OUT/'config').glob('*.json'))+[OUT/'geometry-index.json',OUT/'provenance.json',OUT/'PROTOCOL.txt']:
        files[str(p)]=sha(p)
    for name in ('data.json','evaluation-data.json'):
        a=read(OUT/'audits'/name)
        for p,h in a.get('marker_files',{}).items():assert sha(p)==h;files[p]=h
        files[str(OUT/'audits'/name)]=sha(OUT/'audits'/name)
    files[str(RR/'evaluate_pt.py')]=sha(RR/'evaluate_pt.py')
    write(OUT/'audits/approved.json',dict(complete=True,files=files,smoke=tests,python=sys.executable,
        torch=torch.__version__,planned_optimizer_updates=48000,scheduler_ticks=2000,epochs=400,
        official_initialization=True,smoke_not_used_for_formal=True,unix=time.time()))
    print('APPROVED',flush=True)
if __name__=='__main__':
    RR=PT/'continuation-ddp-20260926'
    main()

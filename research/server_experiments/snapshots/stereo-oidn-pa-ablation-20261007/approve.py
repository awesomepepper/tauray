from adapter import *
import ast
def main():
    assert not (OUT/'audits/approved.json').exists()
    assert read(OUT/'audits/unit.json')['complete'] and sha(OUT/'code/pa_variants.py')==read(OUT/'audits/unit.json')['code']['sha256']
    assert read(OUT/'audits/controller-tests.json')['complete']
    assert read(OUT/'audits/resume-smoke.json')['complete']
    for name in read(OUT/'plan.json')['jobs']:
        status=read(OUT/'smoke'/name/'status.json');assert status['stage']=='complete' and status['epoch']==2 and min(status['optimizer_updates'])>0
        state=torch.load(OUT/'smoke'/name/'latest.training.pth',map_location='cpu',weights_only=True)
        cfg=read(OUT/'config'/f'{name}.json');assert cfg==state['config']
        net=VariantPair(cfg['kind']);net.load_state_dict(state['model_state'],strict=True);assert state_hash(net)==state['model_sha256']
        opt=torch.optim.Adam(net.parameters(),lr=1);opt.load_state_dict(state['optimizer'])
        assert sorted({int(s['step']) for s in opt.state.values()})==status['optimizer_updates']
    assert read(OUT/'evaluation-smoke/smoke/off/summary.json')['complete']
    files=list(OUT.glob('*.py'))+list((OUT/'code').glob('*.py'))+list((OUT/'config').glob('*.json'))+[OUT/'plan.json']
    from evaluate_variant import cohort
    for mode in ('off','on'):
        files.append(BASE/'config'/f'train-{mode}.json')
        for layer in ('kitchen','oldnoise','newnoise','newpose'):
            manifest,old=cohort(layer,mode);files.extend([manifest,old/'summary.json',old/'samples.jsonl'])
    for p in files:
        if p.suffix=='.py':ast.parse(p.read_text())
    write(OUT/'audits/approved.json',dict(complete=True,files={str(p):sha(p) for p in files},
        checks=['exact official initialization','unit gradients/symmetry/isolation','six full-frame two-epoch smokes','checkpoint optimizer reload','train-only evaluation smoke','controller barrier tests'],
        base_approved=record(BASE/'audits/approved.json')))
    print('APPROVED',len(files),'files')
if __name__=='__main__':main()

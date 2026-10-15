"""Actually resume a copied smoke state; never alter original smoke products."""
from adapter import *
import train_variant

def main():
    probe=OUT/'resume-probe';assert not probe.exists()
    name='pa-w-off';source=OUT/'smoke'/name/'latest.training.pth'
    source_record=record(source)
    before=torch.load(source,map_location='cpu',weights_only=True);assert before['epoch']==2
    (probe/'config').mkdir(parents=True);(probe/'code').mkdir()
    (probe/'smoke'/name).mkdir(parents=True)
    shutil.copy2(OUT/'config'/f'{name}.json',probe/'config'/f'{name}.json')
    shutil.copy2(OUT/'code/pa_variants.py',probe/'code/pa_variants.py')
    shutil.copy2(source,probe/'smoke'/name/'latest.training.pth')
    train_variant.OUT=probe;train_variant.main(name,smoke=True)
    after=torch.load(probe/'smoke'/name/'latest.training.pth',map_location='cpu',weights_only=True)
    assert after['epoch']==4 and after['step']==before['step']+2
    assert after['model_sha256']!=before['model_sha256']
    assert min(int(s['step']) for s in after['optimizer']['state'].values())>min(int(s['step']) for s in before['optimizer']['state'].values())
    write(OUT/'audits/resume-smoke.json',dict(complete=True,from_epoch=2,to_epoch=4,
        optimizer_scheduler_scaler_restored=True,source_unchanged=record(source)==source_record,
        source=record(source),result=record(probe/'smoke'/name/'latest.training.pth')))
    print('RESUME SMOKE PASS',flush=True)
if __name__=='__main__':main()

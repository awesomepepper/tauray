import json,statistics
from pathlib import Path
P=Path(__file__).resolve().parent
H4=Path('/data2/syq/stereo-oidn-scf-h4-20261020/on/evaluation/epoch-2000')
BASE=Path('/data2/syq/stereo-oidn-official-six-20260919')
def read(p):return json.loads(p.read_text())
def main():
    assert read(P/'quality/complete.json')['complete'];checks={}
    for layer in ('kitchen','oldnoise','newnoise','newpose'):
        rows=[read(p) for p in sorted((P/'quality'/layer).glob('[0-9]*.json'))]
        scf=read(H4/layer/'summary.json')
        prior=(BASE/'evaluation-hdr-20260923/on' if layer=='kitchen' else
               BASE/'evaluation-train-spot-20260923/on' if layer=='oldnoise' else BASE/'three-layer-spot-20260923/evaluation'/layer/'on')
        mono=read(prior/'summary.json')
        assert set(r['sample'] for r in rows)==set(scf['samples'])
        for method,old in [('scf-h4-wide',scf['results']['scf-h4-on']),('mono-ft',mono['results']['mono-ft-on'])]:
            values=[v for r in rows for v in r['results'][method]]
            measured={k:statistics.mean(v[k] for v in values) for k in ('hdr_rmse','psnr','ssim')}
            delta={k:measured[k]-old[k] for k in measured}
            assert abs(delta['psnr'])<.002 and abs(delta['ssim'])<1e-5 and abs(delta['hdr_rmse'])<1e-4,(layer,method,delta)
            checks[layer+':'+method]=dict(measured=measured,previous=old,delta=delta)
    (P/'quality-audit.json').write_text(json.dumps(dict(complete=True,checks=checks),indent=2)+'\n')
if __name__=='__main__':main()

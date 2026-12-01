"""Read-only PT dataset readiness check; does not create CUDA contexts."""
import argparse,hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DEPLOY=Path('/ssd7/syq/stereo-oidn-migration/repo/research/deployments/rtx4090')
ap=argparse.ArgumentParser()
ap.add_argument('--data-root',type=Path,default=Path('/ssd3/syq/stereo-oidn-pt-input-20260924'))
args=ap.parse_args()
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def mapped(value):
    p=Path(value)
    old=Path('/data1/syq/stereo-oidn-pt-input-20260924')
    if p.is_relative_to(old):return args.data_root/p.relative_to(old)
    if str(p).startswith(('/data1/','/data2/','/data3/')):return DEPLOY/str(p).lstrip('/')
    return p

samples=read(ROOT/'pt-train-samples.json')['samples']
tests=read(ROOT/'pt-test-samples.json')['samples']
assert len(samples)==960 and len(tests)==160
assert {s['spp'] for s in samples}=={1,2,4,8,16}
assert not any(s['scene']=='kitchen' for s in samples)
assert all(s['scene']=='kitchen' for s in tests)
missing=[];verified=set();state_checked=set()
for s in samples:
    color=mapped(s['color_cache'])
    if not color.is_file():missing.append(str(color));continue
    folder=color.parent
    if s['state'] not in state_checked:
        for name in ('state.json','complete.json'):
            if not (folder/name).is_file():missing.append(str(folder/name))
        if not (folder/'complete.json').is_file() or not (folder/'state.json').is_file():continue
        meta=read(folder/'state.json');done=read(folder/'complete.json')
        assert done['complete'] and meta['state']==s['state'] and meta['split']=='train'
        assert done['reference']['passed']
        for rec in [done['static']]+meta['records']+done['colors']:
            p=mapped(rec['path'])
            if not p.is_file():missing.append(str(p));continue
            if str(p) not in verified:
                assert p.stat().st_size==rec['bytes'] and sha(p)==rec['sha256'],p
                verified.add(str(p))
        state_checked.add(s['state'])
missing_test_raw=[]
for s in tests:
    for eye in (0,1):
        p=mapped(s['raw'])/f'eye_{eye}_0.raw'
        if not p.is_file():missing_test_raw.append(str(p))
status=read(ROOT/'status.json') if (ROOT/'status.json').exists() else {}
report=dict(complete=not missing and len(state_checked)==96,training_started=status.get('training_started',False),
            data_root=str(args.data_root),train_pairs=960,test_pairs=160,
            checked_states=len(state_checked),verified_files=len(verified),
            missing_train_files=missing,missing_test_raw_files=missing_test_raw,
            raw_required_for_training=False,final_evaluation_requires_noisy_raw=True,
            note='Do not substitute ReSTIR beauty or reference-exposed training colors for noisy-only PT evaluation')
(ROOT/'pt-input-readiness.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if not k.startswith('missing_')}|{
    'missing_train_file_count':len(missing),'missing_test_raw_file_count':len(missing_test_raw)},indent=2))
raise SystemExit(0 if report['complete'] else 2)

"""CPU-only report/plot test: use existing H16 as both sides, expect zero delta.

This does not evaluate or approve the new model. All fixtures stay in audits.
"""
import os,json,shutil
from pathlib import Path
os.environ['NUMPY_MADVISE_HUGEPAGE']='0'
P=Path(__file__).resolve().parent
FIX=P/'audits/local-report-selftest';FIX.mkdir(exist_ok=True)
target=Path('/data2/syq/stereo-oidn-h16-global-local-20261103/h16')
if (FIX/'local').exists():assert (FIX/'local').resolve()==target
else:(FIX/'local').symlink_to(target,target_is_directory=True)
for name in ('report.py','validate.py'):shutil.copy2(P/'local-test'/name,FIX/name)
src=(P/'local-test/report.py').read_text()
src=src.replace(str(P/'on'),'/data2/syq/stereo-oidn-scf-h16-20261102/on').replace('scf-h16-local-direct-on','scf-h16-on')
exec(compile(src,str(P/'local-test/report.py'),'exec'),{'__file__':str(FIX/'report.py'),'__name__':'__main__'})
src=(P/'local-test/validate.py').read_text()
exec(compile(src,str(P/'local-test/validate.py'),'exec'),{'__file__':str(FIX/'validate.py'),'__name__':'__main__'})
d=json.loads((FIX/'local-results.json').read_text())
for group in ('historical30','h8_regression30'):
    assert d[group]['pooled']['local_vs_h16_pct']==0
    assert all(r['local']==r['h16'] for r in d[group]['regions'])
assert all(r['local']==r['h16'] for r in d['kitchen_AF'])
v=json.loads((FIX/'validation.json').read_text());assert v['complete'] and v['pixel_exact_tiles']==462
(P/'audits/local-report-selftest.json').write_text(json.dumps(dict(complete=True,kind='CPU-only report fixture, not new model inference',identical_inputs_zero_delta=True,validation=v),indent=2)+'\n')

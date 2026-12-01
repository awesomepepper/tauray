"""Read-only source/training audit; writes only this experiment's own report."""
import json,hashlib,subprocess
from pathlib import Path
P=Path(__file__).resolve().parent
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    initial=read(P/'before.json');changed={f:dict(before=h,after=sha(R/f)) for f,h in initial['files'].items() if sha(R/f)!=h}
    assert not changed,changed
    result=read(P/'results-hybrid.json');assert result['complete'] and len(result['quality'])==14
    assert all(q['passed'] and q['camera_identity_checked'] and q['valid_mismatch']==0 and q['visibility_support_mismatch']==0 for q in result['quality'])
    files={str(p.relative_to(P)):sha(p) for p in P.glob('*.py')}
    files.update({str(p.relative_to(P)):sha(p) for p in (P/'repo-build').glob('*')})
    files.update({str(p.relative_to(R)):sha(p) for p in [R/'research/stereo_oidn/stereo_oidn/inference_geometry.py',R/'research/stereo_oidn/stereo_oidn/native_inference/geometry.cu',R/'research/stereo_oidn/stereo_oidn/native_inference/visibility.cu']})
    out=dict(complete=True,source_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),original_dirty_files_unchanged=True,files=files,scope='SCF H4-H4 WideCanvas reuse-on, 7 scenes x 2 poses x both eyes, same checkpoint',checkpoint_sha256='4795d0dc355c2f1e2d3799f82847aa009c024f576aa8232f56ab6f8eb2cc2519')
    (P/'acceptance-audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()

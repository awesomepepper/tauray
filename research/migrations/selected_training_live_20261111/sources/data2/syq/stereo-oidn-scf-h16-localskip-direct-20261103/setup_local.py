"""Mechanically adapt the validated H16 fixed-region test, adding base H16."""
from pathlib import Path
import ast
P=Path(__file__).resolve().parent
OLD=Path('/data2/syq/stereo-oidn-h16-global-local-20261103')
DEST=P/'local-test';DEST.mkdir(exist_ok=False)
def change(s,a,b):
    assert a in s,a
    return s.replace(a,b)
for name in ('infer.py','report.py','validate.py'):
    s=(OLD/name).read_text()
    s=s.replace('/data2/syq/stereo-oidn-scf-h16-20261102/on',str(P/'on'))
    s=s.replace('scf-h16-on','scf-h16-local-direct-on').replace('centered-trunk-h16-h16-scf-splat','centered-trunk-h16-h16-scf-local-direct-splat')
    s=s.replace('stereo_oidn.scf_h16_model','stereo_oidn.scf_h16_localskip_model')
    s=s.replace("'h16'","'local'").replace("'h16/complete.json'","'local/complete.json'")
    s=s.replace('h16=dict(path=str(f)','local=dict(path=str(f)')
    s=s.replace('h16_vs_','local_vs_').replace('h16_better_','local_better_').replace('h16_minus_h8','local_minus_h8')
    if name=='infer.py':
        s=s.replace('torch.cuda.set_per_process_memory_fraction(.30,0)','torch.cuda.set_per_process_memory_fraction(.40,0)')
        s=s.replace("note='Concurrent training; quality only.","note='Post-training fixed quality checks; not a performance benchmark.")
    if name=='report.py':
        line="sources[scene]=dict(baselines={k:files[k] for k in ('mono','h4','h8')},local=dict(path=str(f),sha256=sha(f)),sample=s['sample'])"
        s=change(s,line,line+f"\n    old16=Path({str(OLD)!r})/'h16'/scene/'srgb_pixel_rmse.npy'\n    meta16=read(old16.parent/'sample.json');assert meta16['sample']==s['sample'] and meta16['exposure']==s['exposure']\n    sources[scene]['baselines']['h16']=dict(path=str(old16),sha256=sha(old16))\n    arrays[scene]['h16']=np.load(old16,mmap_mode='r')")
        s=s.replace("('mono','h4','h8','local')","('mono','h4','h8','h16','local')")
        s=change(s,"for k in ('mono','h4','h8'):row['local_vs_'","for k in ('mono','h4','h8','h16'):row['local_vs_'")
        s=change(s,"for k in ('mono','h4','h8'):\n        out['local_vs_'","for k in ('mono','h4','h8','h16'):\n        out['local_vs_'")
        s=change(s,"'local':EXP}","'h16':Path('/data2/syq/stereo-oidn-scf-h16-20261102/on'),'local':EXP}")
        s=change(s,"'local':'scf-h16-local-direct-on'}","'h16':'scf-h16-on','local':'scf-h16-local-direct-on'}")
        s=s.replace("('noisy','official','mono','h4','h8','h8-local','local')","('noisy','official','mono','h4','h8','h8-local','h16','local')")
        s=s.replace('(1920,90+len(rows)*390+75)','(2240,90+len(rows)*390+75)')
        s=s.replace("'H4 error','H8 error','H16 error','Difference: H16 - H8'","'H4 error','H8 error','H16 error','H16 LocalSkip error','Difference: LocalSkip - H16'")
        s=s.replace("a['local'][e,y:y1,x:x1]-a['h8'][e,y:y1,x:x1]","a['local'][e,y:y1,x:x1]-a['h16'][e,y:y1,x:x1]")
        s=s.replace('BLUE: H16 better than H8; RED: worse.','BLUE: LocalSkip better than H16; RED: worse.')
        s=s.replace("H16 {r['local']:.5f}","H16 {r['h16']:.5f} Local {r['local']:.5f}")
        s=s.replace('SCF H16 WideCanvas','SCF H16 LocalSkip-Direct WideCanvas')
        s=s.replace('推理与训练并行，仅质量有效，不报告性能','训练后自动测试，仅评估质量，不报告性能')
    if name=='validate.py':
        s=s.replace("('mono','h4','h8')","('mono','h4','h8','h16')")
        s=s.replace("('mono','h4','h8','local')","('mono','h4','h8','h16','local')")
        s=s.replace("a['local'][e,y:y1,x:x1]-a['h8'][e,y:y1,x:x1]","a['local'][e,y:y1,x:x1]-a['h16'][e,y:y1,x:x1]")
    ast.parse(s);(DEST/name).write_text(s)
print(DEST)

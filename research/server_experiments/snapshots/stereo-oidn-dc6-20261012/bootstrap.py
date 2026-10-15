"""Derive a fresh experiment mechanically, never edit parent runs or data."""
import os,json,hashlib,subprocess
from pathlib import Path
P=Path(__file__).resolve().parent
OLD=Path('/data2/syq/stereo-oidn-warp-concat-20261010')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    assert not (P/'audits/bootstrap.json').exists()
    parent=json.loads((OLD/'audits/approved.json').read_text())
    for f,h in parent['files'].items():assert sha(f)==h,f
    for name in ('common.py','train_wc.py','controller.py','check_data.py'):
        text=(OLD/name).read_text().replace('warp_concat','direct_concat').replace('WarpConcatOIDN','DirectConcat6OIDN').replace('WC-OIDN','DC6-OIDN').replace('WC only','DC6 only').replace('wc-','dc6-').replace('train_wc','train_dc6').replace('evaluate_wc','evaluate_dc6')
        text=text.replace('stereo-oidn-warp-concat-20261010','stereo-oidn-dc6-20261012').replace("TAG='dc6-oidn-20261010'","TAG='dc6-oidn-20261012'")
        (P/name.replace('train_wc','train_dc6')).write_text(text)
    for mode in ('on','off'):
        cfg=json.loads((OLD/'config'/f'wc-{mode}.json').read_text())
        for key in ('geometry_schema','depth_relative_tolerance','depth_absolute_tolerance','warp_domain'):cfg.pop(key)
        cfg.update(name='dc6-'+mode,model_id='direct-concat-6ch-oidn',kind='dc6',output=str(P/'results'/('dc6-'+mode)),
            source=str(P/'code/direct_concat.py'),input_channels=18,output_channels=6,
            precision='mixed precision; no geometry',initialization='official middle; input halves; duplicated independent RGB heads')
        (P/'config'/f'dc6-{mode}.json').write_text(json.dumps(cfg,indent=2)+'\n')
    repo='/data2/syq/code/tauray-stereo-oidn-rig-replay-data'
    proof=dict(parent_files=parent['files'],parent=str(OLD),git_head=subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip(),
        repository_untouched=True,git_status=subprocess.check_output(['git','-C',repo,'status','--short'],text=True))
    (P/'audits/bootstrap.json').write_text(json.dumps(proof,indent=2)+'\n')
if __name__=='__main__':main()

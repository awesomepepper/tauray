import json,hashlib,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OLD=Path('/data2/syq/stereo-oidn-rt-comparison-20261021')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    for f,h in read(ROOT/'sources.json').items():assert sha(f)==h,('changed new source',f)
    for f,h in read(OLD/'sources.json').items():assert sha(f)==h,('changed previous source',f)
    report=read(ROOT/'results.json');previous=read(OLD/'results.json')
    assert report['complete'] and [r for r in report['rows'] if r['method']!='mono-ft-native']==previous['rows']
    q=[read(p) for p in (ROOT/'quality').glob('*/*.json')]
    assert len(q)==104 and len({r['sample'] for r in q})==104
    deltas=[]
    for f in (ROOT/'quality').glob('*/*.json'):
        a=read(f);b=read(OLD/'quality'/f.relative_to(ROOT/'quality'));assert a['sample']==b['sample']
        for x,y in zip(a['results']['mono-ft-native'],b['results']['mono-ft']):
            deltas.append({k:x[k]-y[k] for k in ('hdr_rmse','psnr','ssim')})
    maximum={k:max(abs(r[k]) for r in deltas) for k in deltas[0]}
    assert maximum['psnr']<.1 and maximum['ssim']<.001
    perf=report['new_performance'];assert len(perf)==14 and sum(len(p['frames']) for p in perf.values())==420
    verify=read(ROOT/'live/verify-native-ft/renderer-output-parity.json');assert verify['exact_equal']
    summary=dict(complete=True,quality_pairs=104,quality_eyes=208,performance_cases=14,valid_frames=420,
        unchanged_previous_rows=True,unchanged_sources=True,renderer_writeback=verify,
        parity=read(ROOT/'parity.json'),quality_backend_max_abs_delta=maximum,
        quality_backend_mean_delta={k:statistics.mean(r[k] for r in deltas) for k in deltas[0]},
        report=dict(path=str(ROOT/'RESULTS-with-native-ft.txt'),sha256=sha(ROOT/'RESULTS-with-native-ft.txt')))
    (ROOT/'final-audit.json').write_text(json.dumps(summary,indent=2)+'\n');print({k:v for k,v in summary.items() if k!='parity'})
if __name__=='__main__':main()

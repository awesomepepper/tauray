import json,statistics,csv,importlib.util,argparse
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('historical_report','/data3/syq/stereo-oidn-rt-scf-fullprofile-20261025/report.py')
parser=importlib.util.module_from_spec(spec);spec.loader.exec_module(parser)
def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(s) for s in p.read_text().splitlines()]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tag',default='v4');ap.add_argument('--baseline');args=ap.parse_args()
    full=[];detail=[];quality=[]
    scenes=('kitchen','bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room')
    for scene in scenes:
        for pose in ('p00','p08'):
            for variant in ('before','after'):
                tag=(args.baseline or args.tag) if variant=='before' else args.tag
                d=P/'live'/f'{tag}-{scene}-{pose}-{variant}'
                if not (d/'complete.json').exists():continue
                fs=lines(d/'frame-timing.jsonl');ws=lines(d/'worker.jsonl');vs=parser.vkframes(d/'vulkan-timing.log')
                assert len(fs)==len(ws)==66
                lat=[]
                for i in range(16,46):
                    v=vs[i]
                    r=dict(frame_ms=fs[i]['completed_frame_ms'],render_ms=sum(v[k] for k in ('scene update','envmap','gbuffer rasterization','restir native left','restir native right','stereo restir v2.1')),
                           prepare_ms=ws[i]['prepare_gpu_ms'],forward_ms=ws[i]['network_gpu_ms'],post_ms=ws[i]['inverse_write_gpu_ms'],display_ms=v['tonemap (2 viewports)']+v['copy gbuffer'])
                    r['bridge_other_ms']=r['frame_ms']-sum(r[k] for k in ('render_ms','prepare_ms','forward_ms','post_ms','display_ms'));lat.append(r)
                full.append(dict(scene=scene,pose=pose,variant=variant,**{k:statistics.mean(v[k] for v in lat) for k in lat[0]},p95_ms=float(np.percentile([v['frame_ms'] for v in lat],95))))
                events=[r['stages'] for r in ws[46:66]]
                detail.append(dict(scene=scene,pose=pose,variant=variant,**{k:statistics.median(v[k] for v in events) for k in events[0]}))
                if variant=='after' or args.baseline is None:
                    q=read(d/'quality.json');assert q['passed'] and q['camera_identity_checked'];quality.append(dict(scene=scene,pose=pose,variant=variant,**q))
    average={v:{k:statistics.mean(r[k] for r in full if r['variant']==v) for k in ('frame_ms','render_ms','prepare_ms','forward_ms','post_ms','display_ms','bridge_other_ms')} for v in ('before','after') if any(r['variant']==v for r in full)}
    stage={v:{k:statistics.mean(r[k] for r in detail if r['variant']==v) for k in detail[0] if k not in ('scene','pose','variant')} for v in average} if detail else {}
    delta=[dict(hdr_abs=abs(a['hdr_rmse']-b['hdr_rmse']),hdr_rel=abs(a['hdr_rmse']/b['hdr_rmse']-1),psnr=abs(a['psnr']-b['psnr']),ssim=abs(a['ssim']-b['ssim'])) for q in quality for a,b in zip(q['after'],q['before'])]
    result=dict(complete=len(full)==28,tasks=len(full),average=average,stages=stage,fullframe=full,detail=detail,quality=quality,worst_quality={k:max(v[k] for v in delta) for k in delta[0]} if delta else {})
    (P/f'results-{args.tag}.json').write_text(json.dumps(result,indent=2)+'\n')
    if full:
        for name,rows in [('fullframe',full),('stages',detail)]:
            with (P/f'{name}-{args.tag}.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(dict(complete=result['complete'],tasks=len(full),average=average,stages=stage,worst_quality=result['worst_quality']),indent=2))
if __name__=='__main__':main()

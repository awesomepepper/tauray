import json,statistics,csv,argparse
from pathlib import Path
import numpy as np
from trace_groups import parse,old
P=Path(__file__).resolve().parent
SCENES=['kitchen','bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room']
METHODS=['rt-balanced','scf-h8-wide']
def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(x) for x in p.read_text().splitlines()]
def csvout(name,rows):
    if not rows:return
    with (P/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def main():
    full=[];stages=[];busy=[];qualities=[];profile=[]
    for scene in SCENES:
        for method in METHODS:
            lat=[];detail=[];traces=[]
            for pose in ('p00','p08'):
                d=P/'live'/f'{scene}-{pose}-{method}'
                if not (d/'complete.json').exists():continue
                fs=lines(d/'frame-timing.jsonl');ws=lines(d/'worker.jsonl');vs=old.vkframes(d/'vulkan-timing.log')
                assert len(fs)==len(ws)==66
                if method=='scf-h8-wide':
                    q=read(d/'quality.json');assert q['camera_identity_checked'];qualities.append(dict(scene=scene,pose=pose,**q))
                for i in range(16,46):
                    v=vs[i];r=dict(frame_ms=fs[i]['completed_frame_ms'],render_ms=sum(v[k] for k in ('scene update','envmap','gbuffer rasterization','restir native left','restir native right','stereo restir v2.1')),prepare_ms=ws[i]['prepare_gpu_ms'],execute_ms=ws[i]['network_gpu_ms'],post_ms=ws[i]['inverse_write_gpu_ms'],display_ms=v['tonemap (2 viewports)']+v['copy gbuffer'])
                    r['bridge_other_ms']=r['frame_ms']-sum(r[k] for k in ('render_ms','prepare_ms','execute_ms','post_ms','display_ms'));lat.append(r)
                detail.extend(x['stages'] for x in ws[46:62])
                for i in range(62,66):
                    path=d/f"{'rt' if method=='rt-balanced' else 'h8'}-trace-{i}.json"
                    traced=parse(path,method=='rt-balanced');traces.append(traced)
                    profile.append(dict(scene=scene,pose=pose,method=method,frame=i,prepare_profile_ms=ws[i]['prepare_gpu_ms'],execute_profile_ms=ws[i]['network_gpu_ms'],gpu_busy_ms=traced['total_busy_ms'],gpu_span_ms=traced['gpu_span_ms'],unattributed_ms=traced['groups'].get('unattributed',0)))
            if not lat:continue
            full.append(dict(scene=scene,method=method,frames=len(lat),**{k:statistics.mean(x[k] for x in lat) for k in lat[0]},p95_ms=float(np.percentile([x['frame_ms'] for x in lat],95))))
            for k in detail[0]:stages.append(dict(scene=scene,method=method,stage=k,ms=statistics.mean(x[k] for x in detail),samples=len(detail)))
            for k in sorted(set().union(*(x['groups'].keys() for x in traces))):
                busy.append(dict(scene=scene,method=method,stage=k,ms=statistics.mean(x['groups'].get(k,0) for x in traces),samples=len(traces)))
    average={m:{k:statistics.mean(x[k] for x in full if x['method']==m) for k in ('render_ms','prepare_ms','execute_ms','post_ms','display_ms','bridge_other_ms','frame_ms')} for m in METHODS if any(x['method']==m for x in full)}
    delta=[dict(hdr_abs=abs(a['hdr_rmse']-b['hdr_rmse']),hdr_rel=abs(a['hdr_rmse']/b['hdr_rmse']-1),psnr=abs(a['psnr']-b['psnr']),ssim=abs(a['ssim']-b['ssim'])) for q in qualities for a,b in zip(q['optimized'],q['original'])]
    degradation=max([0.]+[a['hdr_rmse']/b['hdr_rmse']-1 for q in qualities for a,b in zip(q['optimized'],q['original'])])
    result=dict(complete=len(full)==14 and all(x['frames']==60 for x in full),fullframe=full,event_stages=stages,busy_stages=busy,quality=qualities,profile_diagnostics=profile,average=average,worst_quality={k:max(x[k] for x in delta) for k in delta[0]} if delta else {},worst_hdr_degradation_relative=degradation)
    failed=[read(p) for p in (P/'failed').glob('*/quality.json')]
    allq=qualities+failed
    result['retained_failed_trials']=failed
    result['worst_all_trials_hdr_degradation_relative']=max([0.]+[a['hdr_rmse']/b['hdr_rmse']-1 for q in allq for a,b in zip(q['optimized'],q['original'])])
    (P/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    for name,rows in [('fullframe.csv',full),('event-stages.csv',stages),('gpu-busy-stages.csv',busy),('profile-diagnostics.csv',profile)]:csvout(name,rows)
    print(json.dumps(dict(complete=result['complete'],cases=len(qualities),average=average,worst_quality=result['worst_quality']),indent=2))
if __name__=='__main__':main()

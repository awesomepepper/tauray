"""Continue reference refinement until every final acceptance check passes."""
import signal,fcntl,csv,traceback
from common import *
import run as jobs
import adaptive_reference as ar
from scoring_windows import VERSION, WINDOWS, scored, support, RETURN_POSES
import paired_return

DYNAMIC=('lateral','turn_stop')
WORK=OUT/'paired-windows-workflow.json'

def numerical_view(t):
    tag,path,view=ar.snapshot(t)
    if t=='lateral':
        original=view['frames']
        frames={k:original[str(RETURN_POSES.get(int(k),int(k)))] for k in original}
        view=dict(view,frames=frames,paired_return_to_outward=RETURN_POSES)
        # JSON roundtrip normalizes keys for exact comparison after restart.
        view=json.loads(json.dumps(view))
        tag=hashlib.sha256(json.dumps(view,sort_keys=True).encode()).hexdigest()[:20]
        path=ar.BASE/t/'views'/f'{tag}.json'
        if not path.exists():write(path,view)
    return tag,path,view

def select_view(t):
    tag,path,view=numerical_view(t)
    tag=VERSION+'-'+tag
    os.environ['VR_REFERENCE_VIEW']=str(path);os.environ['VR_ADAPTIVE_TAG']=tag
    os.environ['VR_EVAL_FRAMES']=','.join(map(str,scored(t)))
    return tag,path,view

def evaluate(t,phase):
    tag,path,view=select_view(t)
    dest=OUT/'metrics-adaptive'/t/tag/phase
    jobs.job(OUT/'jobs-adaptive'/t/tag/phase,[PY,'-u',str(HERE/'evaluate.py'),t,'0']+(['--pilot'] if phase=='pilot' else []))
    s=read(dest/'summary.json')
    assert s['reference_view']==view
    assert s['frames']==scored(t) and set(s['segments'])==set(WINDOWS[t])
    return s,dest/'summary.json'

def select_video_view(t):
    # Freeze original balanced reference pairs for continuous video. No off-window
    # view enters the high-precision refinement queue because of its JOD.
    plan=ar.build_plan(t)
    frames={}
    for gid,g in plan['groups'].items():
        source=min(g['sources'],key=lambda s:(abs(s['spp']-4096),s['directory']))
        for i in g['frames']:
            frames[str(i)]=dict(directory=source['directory'],spp=source['spp'],group=gid)
    view=dict(trajectory=t,frames=frames,independent_halves=True,scope='continuous_video')
    tag=VERSION+'-video-'+hashlib.sha256(json.dumps(view,sort_keys=True).encode()).hexdigest()[:20]
    path=ar.BASE/t/'views'/f'{tag}.json'
    if not path.exists():write(path,view)
    os.environ['VR_REFERENCE_VIEW']=str(path);os.environ['VR_ADAPTIVE_TAG']=tag
    os.environ.pop('VR_EVAL_FRAMES',None)
    return tag,path,view

def video(t):
    tag,path,view=select_video_view(t)
    jobs.job(OUT/'jobs-adaptive'/t/tag/'video',[PY,'-u',str(HERE/'video.py'),t,'0'])
    dest=OUT/'video-metrics-adaptive'/t/tag/'summary.json';s=read(dest)
    assert s['reference_view']==view
    return s,dest

def step(t,work):
    entry=work[t];pending=ar.BASE/t/'paired-windows-pending.json'
    if pending.exists():
        p=read(pending)
        ar.publish_refinements(t,p)
        if p['next']<len(p['changes']):
            c=p['changes'][p['next']];ar.grow(t,c['group'],c['target_spp'],jobs.job)
            p['next']+=1;write(pending,p)
            return
    s,npath=evaluate(t,entry['phase'])
    tag,view_path,view=numerical_view(t)
    history=ar.BASE/t/'windows-iterations.jsonl'
    event=dict(unix=time.time(),tag=tag,phase=entry['phase'],numerical=str(npath),passed=s['reference_acceptance']['passed'],
               failed_checks=len(s['reference_acceptance']['failures']),min_spp=min(f['spp'] for f in view['frames'].values()),max_spp=max(f['spp'] for f in view['frames'].values()))
    with history.open('a') as f:f.write(json.dumps(event)+'\n')
    if s['reference_acceptance']['passed']:
        if os.environ.get('VR_GLOBAL_DISPATCH')=='1':
            entry.update(numerical=str(npath),reference_view=str(view_path),reference_sufficient=True)
            write(WORK,work)
            return
        v,vpath=video(t)
        assert v['complete']
        entry.update(complete=True,numerical=str(npath),video=str(vpath),reference_view=str(view_path),
                     reference_sufficient=True,video_reference_stable=v['reference_stable'])
        write(WORK,work)
        return
    changes=ar.adjustments(t,s)
    allowed={view['frames'][str(i)]['group'] for i in support(t)}
    assert all(c['group'] in allowed for c in changes)
    assert changes,'Failed acceptance must cause further independent reference sampling'
    write(pending,dict(changes=changes,next=0,source_metric=str(npath),source_view=str(view_path),
                       reason='reference_noise_or_split_stability',execution_timeout=None))
    entry['iterations']=entry.get('iterations',0)+1;write(WORK,work)
    status('reference_refinement_planned',trajectory=t,metric_phase=entry['phase'],pose_groups=len(changes),iteration=entry['iterations'])

def final_tables(decisions):
    metrics=['psnr','ssim','lpips_vgg','hdr_rmse','hdr_relative_rmse','stereo_difference_rmse','bce_asinh','nbi_asinh','rho_asinh','bce_linear_rgb','temporal_asinh_mse','temporal_residual_rmse','newly_visible_rmse','valid_fraction','temporal_valid_fraction']
    columns=['trajectory','scope','first_frame','last_frame','model','eye',*metrics,'jod','jod_split0','jod_split1','video_reference_stable']
    path=OUT/'final-quality-metrics.csv';tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        for t,d in decisions.items():
            n=read(d['numerical']);v=read(d['video'])
            assert n['reference_acceptance']['passed'] and v['complete']
            segments=n['segments'] if t!='static' else {'static':n}
            for model in MODELS:
                for eye in (*EYES,'combined'):
                    base=dict(trajectory=t,model=model,eye=eye)
                    for scope,segment in segments.items():
                        assert segment['reference_acceptance']['passed']
                        values=segment['models'][model]['mean'][eye];frames=segment['frames']
                        writer.writerow(dict(**base,scope=scope,first_frame=frames[0],last_frame=frames[-1],
                                             **{k:values.get(k) for k in metrics}))
                    video_eye='mean' if eye=='combined' else eye
                    scores=v['models'][model]
                    writer.writerow(dict(**base,scope='continuous_video',first_frame=30,last_frame=119,
                                         jod=scores['mean'][video_eye],jod_split0=scores['split0'][video_eye],
                                         jod_split1=scores['split1'][video_eye],video_reference_stable=v['reference_stable']))
    tmp.replace(path)

def freeze_references(static,work):
    assert read(static['numerical'])['reference_acceptance']['passed']
    assert read(static['video'])['reference_stable']
    frozen={'static':static}
    for t in DYNAMIC:
        entry=work[t]
        scores=read(entry['numerical'])
        assert entry['reference_sufficient'] and scores['reference_acceptance']['passed']
        assert scores['frames']==scored(t) and all(scores['segments'][k]['frames']==indices and
            scores['segments'][k]['reference_acceptance']['passed'] for k,indices in WINDOWS[t].items())
        assert read(entry['reference_view'])==scores['reference_view']
        tag,path,view=select_video_view(t)
        frozen[t]=dict(numerical=entry['numerical'],windows_reference=entry['reference_view'],
                       video_tag=tag,video_reference=str(path))
    receipt=OUT/'references-accepted.json'
    if receipt.exists():assert read(receipt)==frozen
    else:write(receipt,frozen)
    return frozen

def video_unit(t,model,eye):
    frozen=read(OUT/'references-accepted.json')[t]
    tag=frozen['video_tag']
    dest=OUT/'jobs-adaptive'/t/tag/'units'/model/eye
    os.environ.update(VR_REFERENCE_VIEW=frozen['video_reference'],VR_ADAPTIVE_TAG=tag,
                      VR_JOB_KIND='metrics',VR_VIDEO_MODEL=model,VR_VIDEO_EYE=eye,
                      VR_STATUS_FILE=str(dest/'status.json'))
    os.environ.pop('VR_EVAL_FRAMES',None)
    jobs.job(dest,[PY,'-u',str(HERE/'video.py'),t,'0'])

def finish_videos(static,work):
    import subprocess
    import concurrent.futures
    frozen=freeze_references(static,work)
    units=[]
    for t in DYNAMIC:
        folder=OUT/'video-metrics-adaptive'/t/frozen[t]['video_tag']
        if (folder/'summary.json').exists():continue
        for model in MODELS:
            for eye in EYES:
                if not all((folder/f'{model}-{kind}-{eye}.json').exists() for kind in ('mean','split0','split1')):
                    units.append([PY,'-u',str(HERE/'adaptive_run.py'),'--video-unit',t,model,eye])
    if units:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(units)) as pool:
            futures=[pool.submit(subprocess.run,cmd,check=True,cwd=REPO) for cmd in units]
            for future in futures:future.result()
    for t in DYNAMIC:
        tag,path,view=select_video_view(t)
        assert tag==frozen[t]['video_tag'] and str(path)==frozen[t]['video_reference']
        folder=OUT/'video-metrics-adaptive'/t/tag
        if not (folder/'summary.json').exists():
            assert all((folder/f'{m}-{k}-{e}.json').exists() for m in MODELS for k in ('mean','split0','split1') for e in EYES)
            jobs.job(OUT/'jobs-adaptive'/t/tag/'video',[PY,'-u',str(HERE/'video.py'),t,'0'],cpu=True)
        result=read(folder/'summary.json')
        assert result['complete'] and result['reference_view']==view
        work[t].update(complete=True,video=str(folder/'summary.json'),video_reference_stable=result['reference_stable'])
    write(WORK,work)

def main():
    signal.signal(signal.SIGTERM,jobs.stop);signal.signal(signal.SIGINT,jobs.stop)
    lock_path = OUT/'lookahead-adaptive.lock' if os.environ.get('VR_QUALITY_LOOKAHEAD') == '1' or os.environ.get('VR_GLOBAL_DISPATCH')=='1' else ROOT/'outputs/gpu-benchmark.lock'
    lock=lock_path.open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (OUT/'GPU_RELEASED').unlink(missing_ok=True)
    static=read(OUT/'decisions.json')['static']
    assert static['reference_sufficient'] and read(static['numerical'])['reference_acceptance']['passed'] and read(static['video'])['reference_stable']
    paired_return.prepare()
    for t in DYNAMIC:
        for name in MODELS:
            assert all((OUT/'predictions'/t/name/f'{i:06d}.npy').exists() for i in FRAMES)
        ar.initialize(t)
        ar.reuse_static_anchor(t)
    work=read(WORK) if WORK.exists() else {t:dict(phase='windows',complete=False,iterations=0) for t in DYNAMIC}
    write(WORK,work)
    global_queue=os.environ.get('VR_GLOBAL_DISPATCH')=='1'
    gate='reference_sufficient' if global_queue else 'complete'
    while not all(e.get(gate) for e in work.values()):
        for t in DYNAMIC:
            if not work[t].get(gate):step(t,work)
    if global_queue:finish_videos(static,work)
    decisions={'static':static,**work}
    assert all(d['reference_sufficient'] for d in decisions.values())
    write(OUT/'decisions-adaptive.json',decisions);final_tables(decisions)
    (OUT/'GPU_RELEASED').touch();status('previews_cpu',gpu_released=True,all_reference_gates_passed=True)
    for t in TRAJECTORIES:
        if t=='static':
            for k in ('VR_REFERENCE_VIEW','VR_ADAPTIVE_TAG','VR_EVAL_FRAMES'):os.environ.pop(k,None)
            spp=static['spp'];tag=f'spp{spp}'
        else:tag,_,_=select_video_view(t);spp=0
        jobs.job(OUT/'jobs-adaptive'/t/tag/'previews',[PY,'-u',str(HERE/'video.py'),t,str(spp),'--previews'],cpu=True)
    write(OUT/'summary.json',dict(complete=True,reference_sufficient=True,protocol_version=VERSION,trajectories=decisions,metrics_csv=str(OUT/'final-quality-metrics.csv')))
    status('complete',reference_sufficient=True)

if __name__=='__main__':
    import sys
    if sys.argv[1:2]==['--video-unit']:
        video_unit(*sys.argv[2:]);sys.exit(0)
    try:main()
    except Exception:
        status('failed',error=traceback.format_exc());raise

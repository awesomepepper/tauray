"""Bounded pure-PT three-layer audit; immutable final weights and evaluator."""
import sys,time,copy,subprocess,traceback,statistics,csv,fcntl
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from pt_common import *
from capture import authenticated,render,reference_check
OLD=BASE/'three-layer-spot-20260923'
RR=ROOT/'continuation-ddp-20260926'
FILES=DATA/'three-layer-spot-20260927'
LAYERS=['oldnoise','newnoise','newpose']
TITLES={'oldnoise':'旧姿态＋旧噪声','newnoise':'旧姿态＋新噪声','newpose':'新姿态＋新噪声'}
NAMES=['noisy','official-weight','pa-pt','mono-ft-pt']
LABELS={'noisy':'未降噪','official-weight':'官方权重独立 OIDN','pa-pt':'PA-PT','mono-ft-pt':'Mono-FT-PT'}

def setup():
    assert not (HERE/'plan.json').exists();verify_sources(True)
    for p in [FILES,HERE/'logs',HERE/'audits',HERE/'evaluation']:p.mkdir(parents=True,exist_ok=True)
    base=read(ROOT/'plan.json');old=read(OLD/'plan.json');old17=read(old['old_plan']['path'])
    assert read(OLD/'acceptance.json')['complete']
    states={s['name']:s for s in base['states'] if s['split']=='train'};selected={};records={}
    def rec(r):authenticated(r);records[r['path']]=r;return r
    forbidden=set()
    def seeds(report):
        for branch in report.get('reference_branches',[]):
            for stream in branch.get('streams',[]):forbidden.update([stream['seed'],stream['seed']+1])
    for state in base['states']:
        seeds(state['reference_audit'])
        for sample in state['samples']:forbidden.update([sample['seed'],sample['seed']+1])
    for layer in ['newnoise','newpose']:
        for sample in read(OLD/'manifests'/f'{layer}-off.json')['samples']:forbidden.update([sample['seed'],sample['seed']+1])
    new_source=read(OLD/'manifests/newpose-off.json')['samples']
    jobs=[]
    for family in FAMILIES:
        gpu=0 if family in ['bathroom','bathroom2','living-room'] else 1
        for pose in ['p00','p08']:
            st=copy.deepcopy(states[f'{family}-d1-{pose}']);st['gpu']=gpu;selected[st['name']]=st
        for pose in ['n00','n06']:
            name=f'{family}-d1-{pose}';sample=next(s for s in new_source if s['capture_scene']==name and s['seed']==710201)
            root=(OLD/'raw/newpose' if family in ['bathroom2','living-room'] else Path(old17['suites']['newpose']['root'])/'raw')/name
            manifest=read(root/'stereo_oidn_capture_manifest.json');rawstate=next(s for s in manifest['scenes'] if s['name']==name)
            profile=read(rec(manifest['profile'])['path']);scene=next(s for s in profile['scenes'] if s['name']==name)
            report=read(root/'adaptive_reference_report.json');assert report['complete'];audit=next(s for s in report['states'] if s['scene']==name);assert audit['passed'];seeds(audit)
            st=copy.deepcopy(states[f'{family}-d1-p00'])
            st.update(name=name,pose=pose,split='test',gpu=gpu,source=sample,scene_path=scene['path'],scene_args=scene.get('arguments',[]),
                replay=rec(rawstate['camera_sequence']),references=rawstate['references_by_frame']['16'],reference_audit=audit,
                reference_spp=rawstate['reference_spp_by_frame']['16'],samples=[])
            newview=read(st['replay']['path'])['frames'][16]['left']['view']
            assert all(newview!=read(s['replay']['path'])['frames'][16]['left']['view'] for s in states.values() if s['scene']==family)
            rec(record(root/'adaptive_reference_report.json'));rec(record(root/'stereo_oidn_capture_manifest.json'))
            selected[name]=st
    # Authenticate target/AOV/geometry and reference branches before capture.
    for st in selected.values():
        for k in ['sample_archive','static_archive','geometry_archive']:rec(st['source'][k])
        rec(st['replay'])
        for pair in st['references']:
            for r in pair:rec(r)
    cohorts={k:[] for k in LAYERS};used=set(forbidden)
    for family in FAMILIES:
        for layer in LAYERS:
            for pose in (['n00','n06'] if layer=='newpose' else ['p00','p08']):
                st=selected[f'{family}-d1-{pose}']
                if layer=='oldnoise':cohorts[layer]+=copy.deepcopy(st['samples']);continue
                batch=[]
                for spp in [1,2,4,8,16]:
                    for slot in range(2):
                        ident=f'{st["name"]}__pt{spp:02d}__seed{slot}__{layer}-20260927';salt=0
                        while True:
                            seed=int.from_bytes(hashlib.sha256(f'{ident}:{salt}'.encode()).digest()[:4],'little')
                            if 0<seed<2**32-1 and not {seed,seed+1}&used:break
                            salt+=1
                        used.update([seed,seed+1])
                        s=dict(id=ident,state=st['name'],scene=family,pose=pose,split='test',spp=spp,seed=seed,eye_rng_z=[seed,seed+1],slot=slot,
                            raw=str(FILES/'raw'/layer/st['name']/ident),color_cache=str(FILES/'unused-training-cache'/(ident+'.npy')))
                        batch.append(s);cohorts[layer].append(s)
                job=copy.deepcopy(st);job['samples']=batch;job['layer']=layer;jobs.append(job)
    assert all(len(v)==120 for v in cohorts.values()) and len(jobs)==24
    for r in base['assets']:rec(r)
    for k in ['pa','mono-ft']:
        p=ROOT/'formal/pa-pt/status.json' if k=='pa' else RR/'formal/mono-ft-pt/status.json';s=read(p)
        assert s['stage']=='complete' and s['epoch']==400;rec(s['checkpoint'])
    write(HERE/'plan.json',dict(states=selected,jobs=jobs,cohorts=cohorts,records=list(records.values()),
        kitchen_summary=record(RR/'evaluation/summary.json'),source_evaluator=record(RR/'evaluate_pt.py'),
        old_pose_ids=['p00','p08'],new_pose_ids=['n00','n06'],spp=[1,2,4,8,16],seeds_per_spp=2,
        pairs_per_layer=120,new_capture_pairs=240,total_evaluation_pairs=360,
        immutable_source=record(ROOT/'source-snapshot.json'),official_weights=record(official.WEIGHT),
        limitations='Seen-scene diagnostic only; old-noise samples were trained on; new views are fixed interpolations, not unseen-scene proof.'))
    write(HERE/'source.json',dict(files={'spot.py':sha(__file__),'plan.json':sha(HERE/'plan.json')}))
    print('SETUP PASS:360 test pairs,240 new pure PT pairs; no new references or training',flush=True)

def verify():
    verify_sources()
    for rel,h in read(HERE/'source.json')['files'].items():assert sha(HERE/rel)==h,rel
    authenticated(read(HERE/'plan.json')['source_evaluator'])

def worker(gpu):
    configure_gpu(gpu);torch.set_num_threads(4);verify();verify_sources(True)
    plan=read(HERE/'plan.json');jobs=[s for s in plan['jobs'] if s['gpu']==gpu]
    for i,st in enumerate(jobs):
        marker=HERE/'audits'/f'{st["layer"]}-{st["name"]}.json'
        if marker.exists():assert read(marker)['complete'];continue
        write(HERE/f'capture-{gpu}.json',dict(stage='capture',completed=i,total=len(jobs),layer=st['layer'],state=st['name'],unix=time.time()))
        for s in st['samples']:
            a=render(st,s)
            if st['layer']=='newnoise':
                old=next(x for x in plan['cohorts']['oldnoise'] if x['state']==s['state'] and x['spp']==s['spp'] and x['slot']==s['slot'])
                assert not np.array_equal(a,raw_pair(old['raw'])),s['id']
        audit=reference_check(st)
        write(marker,dict(complete=True,state=st['name'],layer=st['layer'],reference=audit,
            unchanged_target_aux_geometry=st['source'],new_noisy_different=st['layer']=='newnoise'))
        print('ACCEPTED',gpu,st['layer'],st['name'],audit['fraction'],flush=True)
    write(HERE/f'capture-{gpu}.json',dict(stage='complete',jobs=len(jobs),unix=time.time()))

def evaluate(layer,gpu):
    verify();plan=read(HERE/'plan.json')
    spec=importlib.util.spec_from_file_location('frozen_kitchen_evaluator',RR/'evaluate_pt.py')
    e=importlib.util.module_from_spec(spec);sys.modules[spec.name]=e;spec.loader.exec_module(e)
    e.OUT=HERE/'evaluation'/layer;e.INPUTS=FILES/'inputs'/layer
    e.states=lambda:plan['states']
    e.selected=lambda i:[s for s in plan['cohorts'][layer] if plan['states'][s['state']]['gpu']==i]
    assert len(e.selected(gpu))==60
    e.prepare(gpu);e.evaluate(gpu)

def aggregate(rows):
    result={}
    for name in NAMES:
        pairs=[r for r in rows if r['model']==name];eyes=[v for r in pairs for v in r['metrics']]
        result[name]={k:statistics.mean(v[k] for v in eyes) for k in ['hdr_rmse','srgb_psnr','srgb_ssim']}
        result[name].update(pairs=len(pairs),eye_images=len(eyes))
    return result
def table(lines,group,label):
    for name in NAMES:
        v=group[name];lines.append(f'| {label} | {LABELS[name]} | {v["hdr_rmse"]:.6f} | {v["srgb_psnr"]:.4f} | {v["srgb_ssim"]:.6f} |')
def report():
    verify();plan=read(HERE/'plan.json');summary={};csvrows=[]
    for layer in LAYERS:
        rows=[]
        for gpu in [0,1]:
            d=HERE/'evaluation'/layer/f'gpu-{gpu}';c=read(d/'complete.json');assert c['complete'] and c['pairs']==60;authenticated(c['results'])
            rows += [json.loads(l) for l in (d/'samples.jsonl').read_text().splitlines()]
        assert len(rows)==480 and {(r['sample'],r['model']) for r in rows}=={(s['id'],name) for s in plan['cohorts'][layer] for name in NAMES}
        summary[layer]=dict(overall=aggregate(rows),by_spp={str(s):aggregate([r for r in rows if r['spp']==s]) for s in [1,2,4,8,16]},
            by_scene={scene:aggregate([r for r in rows if r['state'].startswith(scene+'-d1-')]) for scene in FAMILIES})
        for spp,group in [('all',summary[layer]['overall'])]+list(summary[layer]['by_spp'].items()):
            for name,v in group.items():csvrows.append(dict(layer=layer,spp=spp,model=name,**v))
    authenticated(plan['kitchen_summary']);kitchen=read(plan['kitchen_summary']['path']);assert kitchen['complete']
    write(HERE/'summary.json',dict(complete=True,kitchen=kitchen,layers=summary,unix=time.time()))
    lines=['# PT kitchen 与三组训练场景抽查','',
        '模型均固定第400轮；三组各六场景×两姿态×五档SPP×两种子=120对/240眼图。只新增240对PT noisy，旧数据与模型不变。',
        '旧姿态p00/p08；新姿态n00/n06。新种子与当前PT训练、已知参考流和旧抽查种子互斥。',
        '沿用kitchen评测：noisy-only共享曝光，原始HDR逐眼RMSE均值；官方Hable+sRGB、曝光1、官方PSNR/SSIM。',
        '官方权重为独立双眼UNet/TZA，不是原生RT API。旧噪声用于过训练；新姿态是同场景插值，不能证明未见场景泛化。','']
    for title,s in [('kitchen',kitchen)]+[(TITLES[k],v) for k,v in summary.items()]:
        lines += ['## '+title,'','| SPP | 方法 | HDR RMSE ↓ | sRGB PSNR ↑ (dB) | sRGB SSIM ↑ |','|---|---|---:|---:|---:|']
        table(lines,s['overall'],'总体')
        for spp,group in s['by_spp'].items():table(lines,group,spp)
        lines.append('')
    lines += ['## 同姿态新噪声减旧噪声：sRGB PSNR变化','','| SPP | 方法 | 新−旧 dB |','|---|---|---:|']
    for spp in ['all','1','2','4','8','16']:
        def group(layer):return summary[layer]['overall'] if spp=='all' else summary[layer]['by_spp'][spp]
        for name in NAMES:lines.append(f'| {spp} | {LABELS[name]} | {group("newnoise")[name]["srgb_psnr"]-group("oldnoise")[name]["srgb_psnr"]:+.4f} |')
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')
    with (HERE/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(csvrows[0]));w.writeheader();w.writerows(csvrows)

def parallel(jobs):
    ps=[]
    for label,args in jobs:
        cmd=[PY,'-u',str(Path(__file__))]+args;write(HERE/'logs'/(label+'.command.json'),cmd)
        with (HERE/'logs'/(label+'.log')).open('a') as f:p=subprocess.Popen(cmd,cwd=HERE,stdout=f,stderr=subprocess.STDOUT)
        ps.append((label,p))
    write(HERE/'children.json',[dict(name=n,pid=p.pid) for n,p in ps])
    errors=[]
    for n,p in ps:
        code=p.wait()
        if code:errors.append((n,code))
    assert not errors,errors
def run():
    with (HERE/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);verify()
        write(HERE/'status.json',dict(stage='capture',unix=time.time()));parallel([(f'capture-{i}',['worker',str(i)]) for i in [0,1]])
        for layer in LAYERS:
            write(HERE/'status.json',dict(stage='preprocess-test',layer=layer,unix=time.time()))
            parallel([(f'{layer}-{i}',['evaluate',layer,str(i)]) for i in [0,1]])
        report();write(HERE/'status.json',dict(stage='complete',report=str(HERE/'REPORT.md'),unix=time.time()))
if __name__=='__main__':
    try:
        if sys.argv[1]=='setup':setup()
        elif sys.argv[1]=='worker':worker(int(sys.argv[2]))
        elif sys.argv[1]=='evaluate':evaluate(sys.argv[2],int(sys.argv[3]))
        elif sys.argv[1]=='report':report()
        elif sys.argv[1]=='run':run()
    except BaseException as e:
        write(HERE/(f'failure-{os.getpid()}.json'),dict(error=repr(e),traceback=traceback.format_exc(),unix=time.time()));raise

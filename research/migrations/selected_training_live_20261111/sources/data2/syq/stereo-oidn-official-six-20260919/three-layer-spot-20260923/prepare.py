"""Bounded three-layer stereo audit: reuse authenticated data, supplement two scenes."""
import os,sys,json,hashlib,copy,time,shutil,subprocess,importlib.util,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
TRAIN=ROOT.parent
OLD=Path('/data2/syq/stereo-oidn-trainscene-tests-20260917')
RUNTIME=Path('/data2/syq/stereo-oidn-quest3-d1-small-v1/regeneration-mask-20260914/runtime')
CODE=Path('/data3/syq/stereo-oidn-prepare-gpu1-20260916/code')
REPO=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
SOURCE=Path('/data2/syq/stereo-oidn-quest3-d1-training-mask-fixed-20260916/dataset')
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
FAMILIES=['bathroom','bathroom2','living-room','living-room-2','modern-hall','staircase']
GPUS=['GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6','GPU-17b043b5-1d91-1224-f151-ae4faeffe4fc']
SEEDS={'newnoise':[710101,710102],'newpose':[710201,710202]}
POSES={'newnoise':['p00','p08'],'newpose':['n00','n06']}

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def record(p):return dict(path=str(p),sha256=sha(p),bytes=Path(p).stat().st_size)
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+f'.{os.getpid()}.tmp')
    t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def space():assert shutil.disk_usage(ROOT).free>45*1024**3,'45GiB reserve reached'

def setup():
    assert not (ROOT/'plan.json').exists()
    original_plan=read(OLD/'plan.json');profile=read(original_plan['source_profile']['path'])
    assert sha(original_plan['source_dataset']['path'])==original_plan['source_dataset']['sha256']
    assert original_plan['source_dataset']['sha256']==read(TRAIN/'plan.json')['source']['sha256']
    assert sha(original_plan['source_profile']['path'])==original_plan['source_profile']['sha256']
    for rel,h in original_plan['runtime_sha256'].items():assert sha(RUNTIME/rel)==h,rel
    for rel,h in original_plan['code_sha256'].items():assert sha(CODE/rel)==h,rel
    gen=module('spot_pose_generator',OLD/'pose_generator.py')
    capture=read(SOURCE/'capture_manifest.json');audits=read(SOURCE/'reference-acceptance.json')
    accepted={s['scene']:s for s in audits['states']};scenes={s['name']:s for s in capture['scenes']}
    selected={};jobs=[];asset_records=[]
    for family in FAMILIES:
        scene=next(s for s in profile['scenes'] if s['scene_family']==family)
        path=Path(scene['path']);gltf=read(path);asset_records.append(record(path))
        for item in gltf.get('buffers',[])+gltf.get('images',[]):
            uri=item.get('uri','')
            if uri and not uri.startswith('data:'):asset_records.append(record(path.parent/uri))
    for suite in SEEDS:
        oldbase=Path(original_plan['suites'][suite]['root'])
        candidates=read(oldbase/'dataset/dataset_manifest.json')['samples']
        selected[suite]=[s for s in candidates if s['pose_id'] in POSES[suite] and s['seed'] in SEEDS[suite]]
        assert len(selected[suite])==32
        for family in ['bathroom','living-room-2','modern-hall','staircase']:
            for pose in POSES[suite]:
                state=family+'-d1-'+pose
                if suite=='newpose':
                    audit=read(oldbase/'raw'/state/'adaptive_reference_report.json')
                    assert audit['complete'] and all(s['passed'] for s in audit['states'])
                    replay=read(oldbase/'replays'/family/(pose+'.json'))
                    for oldscene in profile['scenes']:
                        if oldscene['scene_family']==family:
                            oldreplay=read(oldscene['stereo_camera_replay'])
                            assert replay['frames'][16]['left']['view']!=oldreplay['frames'][16]['left']['view']
                else:
                    oldreplay=read(oldbase/'replays'/family/(pose+'.json'))
                    src=next(s for s in profile['scenes'] if s['name']==state)
                    assert oldreplay['frames']==read(src['stereo_camera_replay'])['frames']
        for family in ['bathroom2','living-room']:
            for pose in POSES[suite]:
                parent_pose=pose if suite=='newnoise' else 'p00'
                scene=copy.deepcopy(next(s for s in profile['scenes'] if s['scene_family']==family and s['pose_id']==parent_pose))
                replay=copy.deepcopy(read(scene['stereo_camera_replay']));scene['split']='test'
                refpairs=None;reference_audit=None;spp=4096
                if suite=='newpose':
                    a,b=(0,1) if pose=='n00' else (8,10)
                    specpose=gen.PoseSpec(**{k:(getattr(gen.POSES[a],k)+getattr(gen.POSES[b],k))*.5 for k in gen.POSES[a].__dict__})
                    assert specpose not in gen.POSES
                    _,world=gen.camera_world_matrix(read(scene['path']));units=replay['data_classification']['units_per_meter']
                    scene.update(name=f'{family}-d1-{pose}',pose_id=pose,pose_index=16+int(pose[1:]))
                    replay['trajectory_id']=f'{family}-independent-newpose-{pose}'
                    replay['frames']=[gen.rig_frame(world,specpose,units_per_meter=units,frame_id=f'{family}-{pose}-'+('measure' if j==16 else f'warmup-{j:02d}')) for j in range(17)]
                    replay['independent_test_pose']=dict(spec_meters_degrees=specpose.__dict__,midpoint_training_pose_ids=[f'p{a:02d}',f'p{b:02d}'],not_used_for_training=True)
                    for s in profile['scenes']:
                        if s['scene_family']==family:assert replay['frames'][16]['left']['view']!=read(s['stereo_camera_replay'])['frames'][16]['left']['view']
                else:
                    refpairs=scenes[scene['name']]['references_by_frame']['16']
                    reference_audit=accepted[scene['name']];assert reference_audit['passed']
                    spp=scenes[scene['name']]['reference_spp_by_frame']['16']
                    for pair in refpairs:
                        for r in pair:assert sha(r['path'])==r['sha256']
                rp=ROOT/'replays'/suite/family/(pose+'.json');write(rp,replay);scene['stereo_camera_replay']=str(rp)
                cfg=copy.deepcopy(profile);cfg.update(name=scene['name'],scenes=[scene],seeds=SEEDS[suite],devices=[0],reference_spp=spp,
                    reference_seeds=[950101,950102] if suite=='newpose' else profile['reference_seeds'])
                cfg['adaptive_reference']=dict(profile['adaptive_reference'],enabled=suite=='newpose',levels=[4096,8192,16384,32768,65536])
                cfg['independent_evaluation']=dict(suite=suite,test_only=True,never_train_on_this_data=True)
                path=ROOT/'profiles'/suite/(scene['name']+'.json');write(path,cfg)
                jobs.append(dict(suite=suite,name=scene['name'],family=family,pose=pose,gpu=0 if family=='bathroom2' else 1,
                    profile=record(path),replay=record(rp),reference_pairs=refpairs,reference_audit=reference_audit,reference_spp=spp))
    trainseeds={s['seed'] for s in read(TRAIN/'config/train-off.json')['samples']}
    assert not trainseeds.intersection(SEEDS['newnoise']+SEEDS['newpose'])
    for i,j in enumerate(jobs):j['index']=i
    for folder in ['tmp','cache','logs','raw','dataset','manifests']:(ROOT/folder).mkdir(exist_ok=True)
    write(ROOT/'plan.json',dict(jobs=jobs,existing_samples=selected,old_plan=record(OLD/'plan.json'),script=record(__file__),
        runtime=original_plan['runtime_sha256'],preprocess_code=original_plan['code_sha256'],assets=asset_records,
        families=FAMILIES,poses=POSES,seeds=SEEDS,gpus=GPUS,train_seeds=sorted(trainseeds),
        target_pairs_per_layer=48,total_pairs_three_layers=144,
        limits='Two poses and two seeds per scene/mode/layer. Only 8 missing state captures, including 4 new reference states. No full-dataset capture.',
        old_noise_results=str(TRAIN/'evaluation-train-spot-20260923'),reference_policy=original_plan['reference_policy']))
    print('PLAN PASS: 64 reusable independent pairs; 32 new pairs; four new-reference states.',flush=True)

def configure_gpu(index):
    os.environ.update(CUDA_VISIBLE_DEVICES=GPUS[index],DRI_PRIME=f'pci-0000_d{5+index}_00_0',MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE='1',
        TMPDIR=str(ROOT/'tmp'),XDG_CACHE_HOME=str(ROOT/'cache'),PYTHONDONTWRITEBYTECODE='1',NUMPY_MADVISE_HUGEPAGE='0')

def capture_job(index):
    plan=read(ROOT/'plan.json');j=plan['jobs'][index];configure_gpu(j['gpu']);space()
    for rel,h in plan['runtime'].items():assert sha(RUNTIME/rel)==h,rel
    assert sha(j['profile']['path'])==j['profile']['sha256'] and sha(j['replay']['path'])==j['replay']['sha256']
    runner=module('spot_frozen_renderer',RUNTIME/'tools/run_stereo_v21_experiment.py')
    cfg=read(j['profile']['path']);scene=cfg['scenes'][0]
    args=runner.make_parser().parse_args(['capture','--profile',j['profile']['path'],'--output-root',str(ROOT/'raw'/j['suite']),'--keep-raw','all'])
    exp=runner.Experiment(args)
    if j['suite']=='newnoise':
        def reuse():
            exp.initialize_manifest()
            for b,pair in enumerate(j['reference_pairs']):
                for eye,rec in enumerate(pair):
                    assert sha(rec['path'])==rec['sha256'];dest=exp.reference_pair(scene,b,16)[eye];dest.parent.mkdir(parents=True,exist_ok=True)
                    if not dest.exists():shutil.copy2(rec['path'],dest)
                    assert sha(dest)==rec['sha256']
            write(exp.root/'reference-reuse-audit.json',dict(source=j['reference_pairs'],audit=j['reference_audit'],replay=j['replay']))
        exp.prepare_references=reuse
    exp.capture()
    if j['suite']=='newpose':
        audit=read(exp.root/'adaptive_reference_report.json')
        assert audit['complete'] and all(s['passed'] for s in audit['states']),'Reference failed convergence'
    sys.path.insert(0,str(CODE))
    from stereo_oidn.capture import discover_capture
    from stereo_oidn.io import write_manifest
    manifest=discover_capture(j['profile']['path'],exp.root,repo=RUNTIME)
    assert len(manifest['samples'])==4
    write_manifest(exp.root/'stereo_oidn_capture_manifest.json',manifest)
    print('CAPTURE PASS',j['suite'],j['name'],flush=True)

def preprocess_job(index):
    import numpy as np
    plan=read(ROOT/'plan.json');j=plan['jobs'][index];space()
    for rel,h in plan['preprocess_code'].items():assert sha(CODE/rel)==h,rel
    sys.path.insert(0,str(CODE))
    from stereo_oidn import preprocess as pp
    from stereo_oidn.dataset import verify_dataset_archives
    dest=ROOT/'dataset'/j['suite']/j['name'];src=ROOT/'raw'/j['suite']/j['name']/'stereo_oidn_capture_manifest.json'
    def compressed(path,arrays):
        path=Path(path);assert path.resolve().is_relative_to(dest.resolve());space();assert not path.exists()
        assert all(np.isfinite(v).all() for v in arrays.values() if np.issubdtype(v.dtype,np.floating))
        path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
        with np.load(tmp,allow_pickle=False) as z:
            assert all(z[k].dtype==v.dtype and np.array_equal(z[k],v) for k,v in arrays.items())
        tmp.replace(path)
    pp._atomic_npz=compressed
    manifest=pp.preprocess_capture(src,dest,verify_hashes=True,repo=REPO)
    result=verify_dataset_archives(manifest);assert result['samples']==4
    write(dest/'verification.json',dict(result,complete=True,finite=True))
    print('PREPROCESS PASS',j['suite'],j['name'],flush=True)

def worker(gpu):
    configure_gpu(gpu);plan=read(ROOT/'plan.json');assert sha(__file__)==plan['script']['sha256']
    jobs=[j for j in plan['jobs'] if j['gpu']==gpu]
    try:
        for j in jobs:
            for action in ['capture','preprocess']:
                write(ROOT/f'gpu{gpu}-status.json',dict(stage=action,job=j['name'],suite=j['suite'],index=j['index'],unix=time.time()))
                with (ROOT/'logs'/f'{j["index"]}-{action}.log').open('x') as log:
                    subprocess.run([PY,'-B','-u',str(Path(__file__)),action,str(j['index'])],stdout=log,stderr=subprocess.STDOUT,check=True)
        write(ROOT/f'gpu{gpu}-status.json',dict(stage='complete',jobs=len(jobs),unix=time.time()))
    except BaseException as e:
        write(ROOT/f'gpu{gpu}-status.json',dict(stage='failed',error=repr(e),traceback=traceback.format_exc(),unix=time.time()));raise

if __name__=='__main__':
    action=sys.argv[1]
    if action=='setup':setup()
    elif action=='worker':worker(int(sys.argv[2]))
    elif action=='capture':capture_job(int(sys.argv[2]))
    elif action=='preprocess':preprocess_job(int(sys.argv[2]))

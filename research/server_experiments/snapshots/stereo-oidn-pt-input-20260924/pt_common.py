"""Pure point-film PT inputs; immutable official/stereo numerical dependencies."""
import os,sys,json,time,hashlib,math,shutil,importlib.util,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DATA=Path('/data1/syq/stereo-oidn-pt-input-20260924')
BASE=Path('/data2/syq/stereo-oidn-official-six-20260919')
RUNTIME=Path('/data2/syq/stereo-oidn-quest3-d1-small-v1/regeneration-mask-20260914/runtime')
PY='/data3/syq/mono-oidn-official-20260918/env/bin/python'
GPUS=['GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6','GPU-17b043b5-1d91-1224-f151-ae4faeffe4fc']
FAMILIES=['bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room']
GEO=['eye_to_center_splat','eye_to_center_splat_mask','center_to_eye_grid','center_to_eye_mask','depth','stereo_safe_mask','risk_mask']
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE','0');os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
os.environ.setdefault('TMPDIR',str(ROOT/'tmp'));os.environ.setdefault('XDG_CACHE_HOME',str(ROOT/'cache'))
os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR',str(ROOT/'cache/inductor'))
sys.path.insert(0,str(BASE))
import core as official
import numpy as np
import torch
read=official.read;write=official.write;sha=official.sha;record=official.record

def configure_gpu(i):
    os.environ.update(CUDA_VISIBLE_DEVICES=GPUS[i],DRI_PRIME=f'pci-0000_d{5+i}_00_0',MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE='1')
def reserve():
    for p in [ROOT,DATA]:assert shutil.disk_usage(p).free>45*1024**3,f'45GiB reserve reached: {p}'
def verify_sources(runtime=False):
    p=read(ROOT/'plan.json');a=read(BASE/'audits/approved.json');assert a['complete']
    for rel,h in a['code'].items():assert sha(BASE/rel)==h,rel
    for rel,h in read(BASE/'plan.json')['upstream'].items():assert sha(BASE/rel)==h,rel
    assert sha(p['source_profile']['path'])==p['source_profile']['sha256']
    assert sha(official.WEIGHT)==official.WEIGHT_SHA
    assert sha(official.SOURCE)==read(BASE/'plan.json')['source']['sha256']
    if runtime:
        for rel,h in p['runtime'].items():assert sha(RUNTIME/rel)==h,rel
    snapshot=ROOT/'source-snapshot.json'
    if snapshot.exists():
        for rel,h in read(snapshot)['files'].items():assert sha(ROOT/rel)==h,rel
def raw_pair(folder):
    arrays=[]
    for eye in range(2):
        p=Path(folder)/f'eye_{eye}_0.raw';a=np.fromfile(p,dtype='<f4')
        assert a.size==1760*1680*4,p
        a=a.reshape(1760,1680,4)[...,:3].transpose(2,0,1).copy();assert np.isfinite(a).all()
        arrays.append(a)
    return np.stack(arrays)
def save_array(path,a):
    path=Path(path);assert not path.exists();path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.save(f,np.ascontiguousarray(a),allow_pickle=False)
    b=np.load(tmp,mmap_mode='r');assert np.array_equal(a,b);tmp.replace(path)
def cache_state(state):return DATA/'cache'/state['name']
def model(kind):return official.PairNetwork(kind)

def setup():
    assert not (ROOT/'plan.json').exists()
    for p in [DATA,ROOT/'tmp',ROOT/'cache',ROOT/'logs',ROOT/'config',ROOT/'audits',ROOT/'pilots'] :p.mkdir(parents=True,exist_ok=True)
    previous=read(BASE/'plan.json')
    old=read('/data2/syq/stereo-oidn-trainscene-tests-20260917/plan.json')
    assert old['source_dataset']['sha256']==previous['source']['sha256']
    profile=read(old['source_profile']['path'])
    capture=read('/data2/syq/stereo-oidn-quest3-d1-training-mask-fixed-20260916/dataset/capture_manifest.json')
    accepted=read('/data2/syq/stereo-oidn-quest3-d1-training-mask-fixed-20260916/dataset/reference-acceptance.json')
    reports={s['scene']:s for s in accepted['states']};rawscenes={s['name']:s for s in capture['scenes']}
    forbidden=set()
    for s in accepted['states']:
        for b in s.get('reference_branches',[]):
            for stream in b.get('streams',[]):forbidden.update([stream['seed'],stream['seed']+1])
    for s in read(official.SOURCE)['samples']:forbidden.update([s['seed'],s['seed']+1])
    used=set(forbidden);states=[];samples=[];assets={}
    for split in ['train','test']:
        original=read(BASE/'config'/f'{split}-off.json')['samples']
        chosen=[s for s in original if s['seed']==330001]
        assert len(chosen)==(96 if split=='train' else 16)
        for source in chosen:
            name=source['capture_scene'];scene=next(s for s in profile['scenes'] if s['name']==name)
            rp=Path(scene['stereo_camera_replay']);assert reports[name]['passed']
            asset=Path(scene['path']);gltf=read(asset);assets[str(asset)]=record(asset)
            for item in gltf.get('buffers',[])+gltf.get('images',[]):
                uri=item.get('uri','')
                if uri and not uri.startswith('data:'):
                    f=asset.parent/uri
                    if str(f) not in assets:assets[str(f)]=record(f)
            gpu=0 if source['scene'] in ['bathroom','modern-hall','bathroom2','kitchen'] else 1
            state=dict(name=name,scene=source['scene'],pose=source['pose_id'],split=split,gpu=gpu,source=source,
                scene_path=str(asset),scene_args=scene.get('arguments',[]),replay=record(rp),
                references=rawscenes[name]['references_by_frame']['16'],reference_spp=rawscenes[name]['reference_spp_by_frame']['16'],
                reference_audit=reports[name],samples=[])
            for spp in [1,2,4,8,16]:
                for slot in range(2):
                    ident=f'{name}__pt{spp:02d}__seed{slot}'
                    salt=0
                    while True:
                        seed=int.from_bytes(hashlib.sha256(f'pt20260924:{ident}:{salt}'.encode()).digest()[:4],'little')
                        if seed<2**32-1 and seed>0 and not {seed,seed+1}.intersection(used):break
                        salt+=1
                    used.update([seed,seed+1])
                    s=dict(id=ident,state=name,scene=source['scene'],pose=source['pose_id'],split=split,spp=spp,seed=seed,
                        eye_rng_z=[seed,seed+1],slot=slot,raw=str(DATA/'raw'/name/ident),color_cache=str(DATA/'cache'/name/(ident+'.npy')))
                    samples.append(s);state['samples'].append(s)
            states.append(state)
    assert len(states)==112 and len(samples)==1120
    for split in ['train','test']:write(ROOT/'config'/f'{split}.json',dict(samples=[s for s in samples if s['split']==split]))
    for kind in ['pa','mono-ft']:
        write(ROOT/'config'/f'{kind}-pt.json',dict(name=f'{kind}-pt',kind=kind,model_id=official.MODELS[kind],epochs=400,
            global_pair_batch=8,micro_pair_batch=1,gradient_accumulation=8,updates_per_epoch=120,planned_updates=48000,
            scheduler_points=2000,scheduler_interval_updates=24,learning_rate_max=5e-5,lr_warmup=.15,seed=20260924,
            initialization='official TZA only, no ReSTIR checkpoints',freeze=False,full_frame=True,
            loss='unmodified official l1_msssim RT weights [.2]*5',compile='default',precision='AMP; FP32 geometric transfers',
            validation=None,final_epoch=400,gpu_uuid=GPUS[0 if kind=='pa' else 1]))
    write(ROOT/'plan.json',dict(states=states,samples=len(samples),train_pairs=960,test_pairs=160,train_scenes=FAMILIES,test_scenes=['kitchen'],
        source_dataset=record(official.SOURCE),source_profile=old['source_profile'],official_weights=record(official.WEIGHT),
        runtime=old['runtime_sha256'],assets=list(assets.values()),gpu_uuids=GPUS,python=PY,
        renderer='path-tracer',sampler='uniform-random',film='point',max_ray_depth=8,reference_aux_geometry='unchanged authenticated source',
        exposure='reference pair geometric mean in training; noisy-only at inference',reference_noise_mse_fraction_max=.01,
        rng='shader coord.z = eye index + seed; all allocated {seed,seed+1} disjoint across new samples and known reference/old noisy streams',
        reserve_gib=45,raw_root=str(DATA/'raw'),cache_root=str(DATA/'cache'),test_used_for_training=False,
        schedule='400 data epochs x120 planned updates; same 2000-point OneCycle schedule as old study, advance every24 planned updates'))
    verify_sources(True)
    print('SETUP PASS: 96 train states /960 pairs; 16 kitchen states /160 pairs',flush=True)

class PTDataset(torch.utils.data.Dataset):
    def __init__(self,smoke=False):
        self.samples=read(ROOT/'config/train.json')['samples']
        if smoke:self.samples=[s for s in self.samples if s['state'] in ['bathroom-d1-p00','living-room-d1-p00']]
        assert len(self.samples)==(20 if smoke else 960)
        self._epoch=torch.tensor([1],dtype=torch.int64).share_memory_()
    @property
    def epoch(self):return int(self._epoch[0])
    @epoch.setter
    def epoch(self,v):self._epoch[0]=v
    def __len__(self):return len(self.samples)
    def __getitem__(self,index):
        s=self.samples[index];d=DATA/'cache'/s['state'];meta=read(d/'state.json')
        color=np.load(s['color_cache'],mmap_mode='r');aux=np.load(meta['aux_cache'],mmap_mode='r')
        if aux.shape[1]==9:aux=aux[:,3:9]
        x=np.concatenate([color,aux],axis=1);y=np.load(meta['target_cache'],mmap_mode='r')
        gen=torch.Generator().manual_seed(20260924+self.epoch*100000+index)
        cp=torch.randperm(3,generator=gen).tolist();np_=torch.randperm(3,generator=gen).tolist()
        x=x[:,cp+[c+3 for c in cp]+[c+6 for c in np_]].copy();y=np.array(y[:,cp],copy=True)
        flags=tuple(torch.rand((),generator=gen).item()<.5 for _ in range(3))
        x=np.ascontiguousarray(official.spatial(x,*flags));y=np.ascontiguousarray(official.spatial(y,*flags))
        if torch.rand((),generator=gen).item()<.01:x[:,:3]=0;y[:]=0
        g={k:np.load(meta['geometry'][k],mmap_mode='r') for k in GEO};g=official.full_geometry(g,flags)
        return dict(input=torch.from_numpy(x),target=torch.from_numpy(y),geometry={k:torch.from_numpy(v) for k,v in g.items()},id=s['id'])

if __name__=='__main__':setup()

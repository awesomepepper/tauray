"""Prepare only six training scenes. Kitchen remains a read-only test manifest."""
import os,sys,time,collections,faulthandler
from core import *

def save_array(p,a):
    p=Path(p);assert not p.exists(),p
    q=p.with_suffix('.tmp')
    with q.open('wb') as f:np.save(f,np.ascontiguousarray(a),allow_pickle=False)
    q.replace(p)
    check=np.load(p,mmap_mode='r');assert check.shape==a.shape and check.dtype==a.dtype
    assert np.array_equal(check,a,equal_nan=True)

def setup():
    assert not (ROOT/'plan.json').exists()
    source=read(SOURCE);assert sha(WEIGHT)==WEIGHT_SHA
    samples=source['samples'];states=[]
    for reuse in ['off','on']:
        train=[dict(s,split='train') for s in samples if s['scene'] in FAMILIES and s['reuse']==reuse]
        test=[dict(s,split='test') for s in samples if s['scene']=='kitchen' and s['reuse']==reuse]
        assert len(train)==192 and len(test)==32
        assert set(s['seed'] for s in train)=={330001,330002}
        write(ROOT/'config'/f'train-{reuse}.json',{'samples':train,'source':record(SOURCE),'validation':[]})
        write(ROOT/'config'/f'test-{reuse}.json',{'samples':test,'training_access':False})
        for kind in MODELS:
            name=f'{kind}-{reuse}'
            write(ROOT/'config'/(name+'.json'),dict(name=name,model_id=MODELS[kind],kind=kind,reuse=reuse,
                epochs=2000,global_eye_batch=16,global_pair_batch=8,per_rank_pair_batch=4,world_size=2,
                tile_size=256,learning_rate_max=5e-5,lr_warmup=.15,optimizer='official Adam defaults',
                weight_decay=0,gradient_clip=None,loss='official l1_msssim',msssim_weights=[.2]*5,
                extra_stereo_losses=False,freeze=False,precision='mixed with FP32 geometric transfer',
                exposure='sqrt(official_autoexposure(left)*official_autoexposure(right))',
                seed=20260919,output=str(ROOT/'results'/name),validation=None,test_selection=False,
                final_epoch=2000,compile='reduce-overhead',python=PY))
    for state in sorted({s['capture_scene'] for s in samples if s['scene'] in FAMILIES}):
        a=[s for s in samples if s['capture_scene']==state]
        assert len(a)==4
        states.append(dict(name=state,family=a[0]['scene'],samples=a))
    assert len(states)==96
    write(ROOT/'plan.json',dict(created=time.time(),source=record(SOURCE),official_weights=record(WEIGHT),
        upstream_commit='6602ee2ca38a1a2a02135beed8f6e68eed630180',states=states,
        upstream={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'upstream/training').glob('*.py')},
        original_stereo={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'code/stereo_oidn').glob('*.py')},
        train_scenes=FAMILIES,test_scenes=['kitchen'],validation=[],raw_not_modified=True,
        checkpoint_selection='predeclared epoch 2000 only',reserve_gib=45,
        cache=str(CACHE),python=PY,
        deviations=['paired exposure','synchronized paired official augmentations','crop-aware geometry',
        'FP32 geometric transfer under AMP','paired batch and explicit fixed augmentation RNG',
        'new dataset and stereo architectures','official-weight initialization with fresh optimizer',
        'per-epoch weight checkpoints and audits, no validation by user request']))

def prepare():
    faulthandler.dump_traceback_later(120,repeat=True)
    torch.set_num_threads(4);plan=read(ROOT/'plan.json');assert sha(SOURCE)==plan['source']['sha256']
    for i,state in enumerate(plan['states']):
        reserve();d=CACHE/'states'/state['name'];done=d/'complete.json'
        if done.exists():continue
        if d.exists():assert not any(d.iterdir()),f'Incomplete state requires manual inspection: {d}'
        else:d.mkdir()
        start=time.time()
        print('BEGIN STATE',state['name'],flush=True)
        write(ROOT/'status.json',dict(stage='preprocessing',state=state['name'],completed=i,total=96,unix=time.time()))
        samples=state['samples'];verified=[]
        for rec in {r['path']:r for s in samples for k in ['static_archive','geometry_archive','sample_archive'] for r in [s[k]]}.values():
            assert sha(rec['path'])==rec['sha256'],rec['path'];verified.append(rec)
        print('HASH PASS',state['name'],flush=True)
        with np.load(samples[0]['static_archive']['path'],allow_pickle=False) as z:target=z['target']
        print('TARGET LOADED',state['name'],flush=True)
        assert target.shape==(2,3,1760,1680) and np.isfinite(target).all() and target.min()>=0
        exposure,eyes=pair_exposure(target)
        print('EXPOSURE',exposure,eyes,flush=True)
        save_array(d/'target.npy',official_color(target,exposure))
        print('TARGET SAVED',state['name'],flush=True)
        # Geometry stays FP32, never converted with photometric feature transforms.
        with np.load(samples[0]['geometry_archive']['path'],allow_pickle=False) as z:
            for k in GEO_FIELDS:
                a=z[k];assert a.dtype==np.float32 and np.isfinite(a).all(),k
                save_array(d/(k+'.npy'),a)
        aux_first=None;aux_sha=None
        for s in samples:
            with np.load(s['sample_archive']['path'],allow_pickle=False) as z:
                color=z['color'];alb=z['albedo'];nrm=z['normal']
            assert all(np.isfinite(a).all() for a in [color,alb,nrm])
            # Fixed-camera point-sampled primary-hit AOVs must be invariant across
            # all seeds and both reuse modes. Otherwise cannot claim clean features.
            aux=np.concatenate((alb,nrm),1)
            if aux_first is None:aux_first=aux.copy();aux_sha=hashlib.sha256(aux.tobytes()).hexdigest()
            else:assert np.array_equal(aux_first,aux),f'Non-invariant auxiliary maps: {s["id"]}'
            assert alb.min()>=-1e-6 and alb.max()<=1.000001 and nrm.min()>=-1.000001 and nrm.max()<=1.000001
            color=official_color(color,exposure)
            alb=np.clip(alb,0,1).astype(np.float16);nrm=(np.clip(nrm,-1,1)*.5+.5).astype(np.float16)
            save_array(d/(s['id']+'.npy'),np.concatenate((color,alb,nrm),1))
        write(done,dict(complete=True,state=state['name'],exposure=exposure,eye_exposures=eyes,
            input_archive_records=verified,auxiliary_sha256=aux_sha,
            auxiliary_policy='seed/reuse invariant point-sampled primary-hit buffers; not multisample filtered auxiliary images',
            arrays={p.name:record(p) for p in d.glob('*.npy')},elapsed=time.time()-start))
        print('PREPARED',i+1,'/96',state['name'],'seconds',round(time.time()-start,1),flush=True)
    write(ROOT/'audits/preprocessing.json',dict(complete=True,states=96,pairs_per_mode=192,
        states_sha256={s['name']:sha(CACHE/'states'/s['name']/'complete.json') for s in plan['states']},
        source_sha256=sha(SOURCE),test_not_preprocessed=True))

if __name__=='__main__':globals()[sys.argv[1]]()

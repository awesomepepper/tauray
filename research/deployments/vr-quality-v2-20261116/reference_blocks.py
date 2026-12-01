"""Independent bounded render batches; no wall-clock execution limit."""
from common import *

MAX_BLOCK_SPP=8192

def lighting_args(command):
    return [arg for arg in command if arg.startswith(('--gltf-pbrt-metadata-lights=', '--envmap='))]

def refinement_queue(command):
    # Legacy helpers do not propagate explicit scene lighting to their renders.
    return 'parallel-refinements-with-lighting' if lighting_args(command) else 'parallel-refinements'

def schedule(spp):
    assert spp>0 and spp%16==0
    return [min(MAX_BLOCK_SPP,spp//2-start) for start in range(0,spp//2,MAX_BLOCK_SPP)]

def seed_for(t,i,spp,split,block):
    identity=f'vr-quality-v2-blocks-v1/{t}/{i}/{spp}/{split}/{block}'
    return 100000000+int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8],'big')%1900000000

def reference(t,i,spp,folder,job,seed_override=None,stream_accumulator=False,template=None,replay=None):
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    counts=schedule(spp)
    seeds=seed_override or [[seed_for(t,i,spp,s,b) for b in range(len(counts))] for s in range(2)]
    assert len(seeds)==2 and all(len(s)==len(counts) for s in seeds)
    assert len(set(sum(seeds,[])))==2*len(counts)
    plan=dict(total_spp=spp,half_spp=spp//2,block_spp=counts,seeds=seeds,
              independent_halves=True,linear_hdr_weighted_average=True,
              maximum_block_spp=MAX_BLOCK_SPP,split_gpu_command_buffers=True,execution_timeout=None)
    original=template or render_template()
    lights=lighting_args(original)
    if lights:plan['lighting_args']=lights
    if stream_accumulator:plan['stream_accumulator']='atomic float64 prefix sum checkpoints'
    plan_path=folder/'block-plan.json'
    if plan_path.exists():assert read(plan_path)==plan
    else:write(plan_path,plan)
    replay=replay or OUT/"config"/f"{t}.json"
    for split in range(2):
        dest=folder/f'split{split}.npy'
        if dest.exists():continue
        weighted=None;start=0;previous_checkpoint=None
        prefix=folder/f'split{split}-prefix.json'
        if stream_accumulator and prefix.exists():
            committed=read(prefix);start=committed['completed_blocks'];previous_checkpoint=Path(committed['array'])
            weighted=np.load(previous_checkpoint)
            assert weighted.dtype==np.float64 and weighted.shape==(2,3,H,W)
        for b,n in enumerate(counts):
            if b<start:continue
            d=folder/f'split{split}-blocks'/f'{b:04d}'
            saved=d/'rgb.npy'
            if not saved.exists():
                cmd=[original[0],'--preset=reference','--renderer=path-tracer','--sampler=uniform-random','--film=point',
                     f'--samples-per-pixel={n}','--samples-per-pass=8','--progress',f'--rng-seed={seeds[split][b]}',
                     f'--headless={d}/eye_','--display=headless','--devices=1',f'--width={W}',f'--height={H}',
                     '--frames=1','--force-double-sided=on','--tonemap=linear','--exposure=1','--filetype=raw',
                     '--accumulation=off','--warmup-frames=0','--denoiser=none','--taa.sequence-length=1',
                     f'--stereo-camera-replay={replay}',f'--stereo-camera-replay-frame={i}','--max-ray-depth=8',*lights,original[-1]]
                job(d,cmd)
                a=np.stack([np.fromfile(d/f'eye_{e}_0.raw',np.float32).reshape(H,W,4)[...,:3].transpose(2,0,1) for e in range(2)])
                assert np.isfinite(a).all()
                save_array(saved,a)
                for e in range(2):(d/f'eye_{e}_0.raw').unlink()
            else:a=np.load(saved)
            assert a.shape==(2,3,H,W) and np.isfinite(a).all()
            if weighted is None:weighted=np.zeros(a.shape,np.float64)
            weighted+=a.astype(np.float64)*n
            if stream_accumulator:
                next_checkpoint=folder/f'split{split}-prefix-{b+1:06d}.npy'
                save_array(next_checkpoint,weighted)
                write(prefix,dict(completed_blocks=b+1,array=str(next_checkpoint),spp=sum(counts[:b+1])))
                if previous_checkpoint is not None:previous_checkpoint.unlink(missing_ok=True)
                previous_checkpoint=next_checkpoint;saved.unlink(missing_ok=True)
            write(folder/'progress.json',dict(trajectory=t,frame=i,split=split,completed_blocks=b+1,total_blocks=len(counts),
                  split_completed_spp=sum(counts[:b+1]),split_target_spp=spp//2,unix=time.time()))
            print('REFERENCE BLOCK',t,i,spp,'half',split,'block',b+1,'/',len(counts),flush=True)
        save_array(dest,(weighted/(spp//2)).astype(np.float32))
        write(folder/f'split{split}-complete.json',dict(complete=True,spp=spp//2,seeds=seeds[split],block_spp=counts,sha256=sha(dest)))
        if previous_checkpoint is not None:previous_checkpoint.unlink(missing_ok=True)
        # The atomic aggregate replaces the temporary blocks; provenance remains.
        for b in range(len(counts)):(folder/f'split{split}-blocks'/f'{b:04d}'/'rgb.npy').unlink(missing_ok=True)
    a=np.load(folder/'split0.npy');b=np.load(folder/'split1.npy')
    save_array(folder/'mean.npy',(a+b)*.5)
    write(folder/'complete.json',dict(complete=True,**plan,retained=['split0.npy','split1.npy','mean.npy']))

"""Incremental references with disjoint halves and exact-pose sharing."""
from common import *
import math
from reference_blocks import refinement_queue,schedule,reference as render_blocks

BASE=OUT/'adaptive-reference'

def flattened(xs):
    for x in xs:
        if isinstance(x,list):yield from flattened(x)
        else:yield x

def source_seeds(directory):
    m=read(Path(directory)/'complete.json')
    if 'seeds' in m:return set(flattened(m['seeds']))
    if 'prior' in m and 'independent_batch' in m:
        pieces=[source_seeds(m['prior']),source_seeds(m['independent_batch'])]
    else:
        assert m.get('sources'),'Missing independent-sample provenance'
        pieces=[set(flattened(s['seeds'])) if 'seeds' in s else source_seeds(s['directory']) for s in m['sources']]
    seen=set()
    for x in pieces:
        assert not seen.intersection(x),'Reference aggregation would count samples twice'
        seen.update(x)
    return seen

def build_plan(t):
    dest=BASE/t/'plan.json'
    if dest.exists():return read(dest)
    cap=OUT/'capture'/t/MODELS[0]/'capture'
    frames=read(cap/'manifest.json')['frames']
    other=read(OUT/'capture'/t/MODELS[1]/'capture/manifest.json')['frames']
    assert [f['frame'] for f in frames]==FRAMES
    assert all(a['cameras']==b['cameras'] for a,b in zip(frames,other))
    cmd=read(cap.parent/'command.json')['argv'];scene=Path(cmd[-1])
    assert not read(scene).get('animations',[])
    assert not any(x.startswith('--animation') for x in cmd)
    groups={};by_frame={};seen=set()
    for f in frames:
        signature=json.dumps(f['cameras'],sort_keys=True)
        gid=hashlib.sha256(signature.encode()).hexdigest()[:20]
        g=groups.setdefault(gid,dict(frames=[],camera=f['cameras'],sources=[]))
        assert g['camera']==f['cameras'];g['frames'].append(f['frame']);by_frame[str(f['frame'])]=gid
        for d in sorted((OUT/'reference'/t).glob(f'spp*/{f["frame"]:06d}')):
            if not (d/'complete.json').exists():continue
            m=read(d/'complete.json');n=m['total_spp']
            assert n>0 and n%16==0 and all((d/f'{k}.npy').exists() for k in ('mean','split0','split1'))
            seeds=set(flattened(m['seeds']));assert not seen.intersection(seeds),'Overlapping independent source samples'
            seen.update(seeds)
            g['sources'].append(dict(directory=str(d),spp=n,frame=f['frame'],seeds=sorted(seeds)))
    assert all(g['sources'] for g in groups.values()),'Every pose needs an existing balanced reference to bootstrap'
    result=dict(trajectory=t,groups=groups,by_frame=by_frame,scene=str(scene),scene_sha256=sha(scene),
                grouping='exact equality of both camera records; static glTF scene; no cross-pose averaging',frozen_unix=time.time())
    write(dest,result);return result

def merge(sources,dest,extra=None):
    if (dest/'complete.json').exists():return read(dest/'complete.json')
    total=sum(s['spp'] for s in sources);assert total>0
    if len(sources)==1:
        source=Path(sources[0]['directory']);dest.mkdir(parents=True,exist_ok=True)
        for k in ('mean','split0','split1'):
            target=dest/f'{k}.npy';target.unlink(missing_ok=True);os.link(source/f'{k}.npy',target)
        result=dict(complete=True,total_spp=total,half_spp=total//2,sources=sources,independent_halves=True,
                    half0_only_merged_with_half0=True,identical_hardlinks_to=str(source),**(extra or {}))
        write(dest/'complete.json',result);return result
    for split in range(2):
        weighted=None
        for source in sources:
            a=np.load(Path(source['directory'])/f'split{split}.npy')
            assert a.shape==(2,3,H,W) and np.isfinite(a).all()
            if weighted is None:weighted=np.zeros(a.shape,np.float64)
            weighted+=a.astype(np.float64)*source['spp']
        save_array(dest/f'split{split}.npy',(weighted/total).astype(np.float32))
    a=np.load(dest/'split0.npy');b=np.load(dest/'split1.npy')
    save_array(dest/'mean.npy',(a+b)*.5)
    result=dict(complete=True,total_spp=total,half_spp=total//2,sources=sources,
                independent_halves=True,half0_only_merged_with_half0=True,
                hashes={k:sha(dest/f'{k}.npy') for k in ('mean','split0','split1')},**(extra or {}))
    write(dest/'complete.json',result);return result

def state_path(t,gid):return BASE/t/'groups'/gid/'state.json'
def state(t,gid):return read(state_path(t,gid))

def initialize(t):
    plan=build_plan(t)
    for index,(gid,g) in enumerate(plan['groups'].items()):
        p=state_path(t,gid)
        if p.exists():continue
        status('pooling_existing_references',trajectory=t,pose_groups_done=index,pose_groups_total=len(plan['groups']))
        d=p.parent/'rev0000';meta=merge(g['sources'],d,dict(camera_frames=g['frames']))
        write(p,dict(generation=0,directory=str(d),spp=meta['total_spp']))
        print('POOLED',t,g['frames'],'spp',meta['total_spp'],flush=True)
    return plan

def reuse_static_anchor(t):
    marker=BASE/t/'static-anchor-reused.json'
    if marker.exists():return
    plan=build_plan(t);static=read(OUT/'decisions.json')['static'];assert static['reference_sufficient']
    cap=OUT/'capture/static'/MODELS[0]
    camera=read(cap/'capture/manifest.json')['frames'][0]['cameras']
    scene=Path(read(cap/'command.json')['argv'][-1]);assert sha(scene)==plan['scene_sha256']
    source=OUT/'reference/static'/f'spp{static["spp"]}'/'000030'
    assert read(source/'complete.json')['total_spp']==static['spp']
    done=[]
    for gid,g in plan['groups'].items():
        if g['camera']!=camera:continue
        old=state(t,gid)
        # A crash after committing state is detected from the aggregate receipt.
        prior=read(Path(old['directory'])/'complete.json')
        if prior.get('reused_qualified_static_anchor') or source_seeds(source) <= source_seeds(old['directory']):
            done.append(gid);continue
        generation=old['generation']+1;dest=state_path(t,gid).parent/f'rev{generation:04d}'
        assert not source_seeds(old['directory']).intersection(source_seeds(source))
        meta=merge([dict(directory=old['directory'],spp=old['spp']),dict(directory=str(source),spp=static['spp'])],dest,
                   dict(camera_frames=g['frames'],reused_qualified_static_anchor=True))
        write(state_path(t,gid),dict(generation=generation,directory=str(dest),spp=meta['total_spp']));done.append(gid)
    write(marker,dict(complete=True,groups=done,static_source=str(source),static_spp=static['spp'],exact_camera_and_scene_match=True))

def seeds(identity,spp):
    path=BASE/'seed-registry.json'
    if path.exists():registry=read(path)
    else:
        reserved=set()
        for f in (OUT/'reference').rglob('block-plan.json'):reserved.update(flattened(read(f)['seeds']))
        decisions=OUT/'decisions.json'
        if decisions.exists():
            static=read(decisions)['static']
            reserved.update(source_seeds(OUT/'reference/static'/f'spp{static["spp"]}'/'000030'))
        registry=dict(reserved=sorted(reserved),allocated={})
    used=set(registry['reserved'])|set(registry['allocated'].values());out=[]
    for split in range(2):
        row=[]
        for b in range(len(schedule(spp))):
            key=f'{identity}/{split}/{b}'
            if key not in registry['allocated']:
                n=100000000+int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'big')%1900000000
                while n in used:n=100000000+(n-100000000+1)%1900000000
                registry['allocated'][key]=n;used.add(n)
            row.append(registry['allocated'][key])
        out.append(row)
    write(path,registry);return out

def shared_pose_sources(t, gid):
    """Union complete equal-pose references while counting a shared seed only once."""
    other = {'lateral': 'turn_stop', 'turn_stop': 'lateral'}[t]
    if not state_path(other, gid).is_file():
        return []
    plan, peer = build_plan(t), build_plan(other)
    if (plan['scene_sha256'] != peer['scene_sha256'] or
            plan['groups'][gid]['camera'] != peer['groups'][gid]['camera']):
        return []
    ours, theirs = state(t, gid), state(other, gid)
    if not (source_seeds(theirs['directory']) - source_seeds(ours['directory'])):
        return []

    # The second aggregate can include our static reference. Descend its
    # provenance until each extra branch is independent and still on disk.
    for first, second in ((theirs, ours), (ours, theirs)):
        seen = source_seeds(first['directory'])
        pieces = [dict(directory=first['directory'], spp=first['spp'])]
        def collect(directory):
            directory = Path(directory)
            seeds_here = source_seeds(directory)
            if seeds_here <= seen:
                return True
            meta = read(directory/'complete.json')
            if seen.isdisjoint(seeds_here) and all(
                    (directory/f'split{i}.npy').exists() for i in range(2)):
                pieces.append(dict(directory=str(directory), spp=meta['total_spp']))
                seen.update(seeds_here)
                return True
            children = meta.get('sources', [])
            return bool(children) and all('directory' in s and collect(s['directory']) for s in children)
        if collect(second['directory']):
            return pieces
    return []

def publish_refinements(t, pending):
    """Only the foreground allocator assigns seeds. Workers consume its immutable tickets."""
    other = 'turn_stop' if t == 'lateral' else 'lateral'
    peer = build_plan(other)['groups']
    groups = build_plan(t)['groups']
    for change in pending['changes'][pending['next']:]:
        gid = change['group']
        if gid in peer:
            continue
        old = state(t, gid)
        target = change['target_spp']
        if target <= old['spp']:
            continue
        generation = old['generation'] + 1
        dest = state_path(t,gid).parent/f'rev{generation:04d}'
        ticket = BASE/refinement_queue(render_template())/t/f'{gid}-{generation}-{target}.json'
        if ticket.exists():
            continue
        added = target-old['spp']
        identity = f'adaptive-v1/{t}/{gid}/{generation}/{target}'
        write(ticket,dict(trajectory=t,frame=groups[gid]['frames'][0],batch=str(dest/'added-samples'),
                          spp=added,seeds=seeds(identity,added),state=str(state_path(t,gid)),
                          previous_generation=old['generation'],previous_spp=old['spp']))

def grow(t,gid,target,job):
    old=state(t,gid)
    if old['spp']>=target:return
    g=build_plan(t)['groups'][gid];generation=old['generation']+1
    dest=state_path(t,gid).parent/f'rev{generation:04d}';batch=dest/'added-samples';added=target-old['spp']
    # Resume a partially rendered batch exactly as planned. For a fresh
    # generation, acquire all available independent samples before rendering.
    if not batch.exists():
        sources = shared_pose_sources(t, gid)
        if sources:
            meta = merge(sources, dest, dict(camera_frames=g['frames'], cross_trajectory_reuse=True))
            assert meta['total_spp'] > old['spp']
            write(state_path(t,gid),dict(generation=generation,directory=str(dest),spp=meta['total_spp']))
            print('SHARED POSE',t,g['frames'],'spp',meta['total_spp'],flush=True)
            return grow(t, gid, target, job)
    identity=f'adaptive-v1/{t}/{gid}/{generation}/{target}'
    status('refining_reference',trajectory=t,frames=g['frames'],previous_spp=old['spp'],target_spp=target)
    from reference_pool import lock
    with lock(dest/'render-batch.lock'):
        render_blocks(t,g['frames'][0],added,batch,job,seed_override=seeds(identity,added),stream_accumulator=True)
    meta=merge([dict(directory=old['directory'],spp=old['spp']),dict(directory=str(batch),spp=added)],dest,
               dict(camera_frames=g['frames'],seed_identity=identity))
    write(state_path(t,gid),dict(generation=generation,directory=str(dest),spp=meta['total_spp']))
    # Keep the latest two aggregate revisions. Originals and all provenance stay.
    for k in ('mean','split0','split1'):(batch/f'{k}.npy').unlink(missing_ok=True)
    write(batch/'arrays-replaced-by-aggregate.json',dict(aggregate=str(dest),unix=time.time()))
    for d in dest.parent.glob('rev*'):
        if d.is_dir() and d.name[3:].isdigit() and int(d.name[3:])<generation-1:
            for k in ('mean','split0','split1'):(d/f'{k}.npy').unlink(missing_ok=True)
            write(d/'arrays-pruned.json',dict(reason='superseded aggregate; latest two revisions retained',unix=time.time()))
    print('REFINED',t,g['frames'],'spp',target,flush=True)

def snapshot(t):
    plan=build_plan(t);states={gid:state(t,gid) for gid in plan['groups']}
    frames={i:dict(**states[gid],group=gid) for i,gid in plan['by_frame'].items()}
    view=dict(trajectory=t,frames=frames,independent_halves=True,pose_plan=str(BASE/t/'plan.json'))
    tag=hashlib.sha256(json.dumps(view,sort_keys=True).encode()).hexdigest()[:20]
    path=BASE/t/'views'/f'{tag}.json'
    if not path.exists():write(path,view)
    return tag,path,view

def adjustments(t,summary,video_failed=False):
    plan=build_plan(t);factors={}
    def add(i,factor):
        gid=summary['reference_view']['frames'][str(i)]['group'] if 'reference_view' in summary else plan['by_frame'][str(i)];factors[gid]=max(factors.get(gid,0),factor)
    failures=summary['reference_acceptance']['failures']
    for f in failures:
        if f['kind']=='reference_noise':
            r=f['ratio'];factor=min(4.,max(2.,19*r/(1-r))) if r is not None and 0<r<1 else 2.
            if f['metric']=='temporal' and summary.get('per_frame_metric_dir'):
                rows=read(Path(summary['per_frame_metric_dir'])/f'frame-{f["frame"]:06d}.json')
                row=next(x for x in rows if x['model']==f['model'] and x['eye']==f['eye'] and x['reference']=='mean')
                current=row.get('reference_noise_temporal_current');previous=row.get('reference_noise_temporal_previous')
                if current is not None and previous is not None and current+previous>0:
                    if current>=.25*(current+previous):add(f['frame'],factor)
                    if previous>=.25*(current+previous):add(f['frame']-1,factor)
                else:add(f['frame'],factor);add(f['frame']-1,factor)
            else:
                add(f['frame'],factor)
                if f['metric']=='temporal':add(f['frame']-1,factor)
        else:
            for i in f.get('segment_frames',summary['frames']):add(i,2.);add(i-1,2.)
    if video_failed:
        for i in FRAMES:add(i,2.)
    return [dict(group=g,previous_spp=state(t,g)['spp'],target_spp=math.ceil(state(t,g)['spp']*f/8192)*8192,
                 frames=plan['groups'][g]['frames'],factor=f) for g,f in factors.items()]

if __name__=='__main__':
    import sys
    for t in sys.argv[1:] or ('lateral','turn_stop'):initialize(t)

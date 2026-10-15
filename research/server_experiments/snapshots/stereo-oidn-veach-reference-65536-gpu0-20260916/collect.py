"""Veach-ajar remaining 14 states, physical GPU0 only; independent outputs."""
import fcntl,importlib.util,json,os,shutil,signal,subprocess,sys,time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
PREVIOUS=Path('/data3/syq/stereo-oidn-reference-pilot-mask-20260916')
spec=importlib.util.spec_from_file_location('original_pilot',PREVIOUS/'pilot.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
old.ROOT=ROOT  # Imported render helper writes ONLY into this new job directory.
SPP=16384
DELTA=49152
TARGET=65536
PASSED=Path('/data3/syq/stereo-oidn-veach-reference-pilot-65536-20260916')
GPU='GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6'
def save(name,value):old.save(ROOT/name,value)
def status(stage,**kw):
    kw.update(total_jobs=28,gpu_physical_index=0,gpu_uuid=GPU)
    value={'stage':stage,'utc':old.now(),'scope':'veach-ajar remaining 14 states only',**kw}
    save('status.json',value);print(json.dumps(value),flush=True)
old.status=status
def space():assert shutil.disk_usage(ROOT).free>25*1024**3,'data2 free space below 25 GiB'
def check_code(plan):
    assert old.sha(old.PROFILE)==plan['source_profile_sha256']
    assert old.sha(old.SOURCE/'stereo_oidn_capture_manifest.json')==plan['source_capture_sha256']
    inventory=json.loads((old.JOB/'runtime-sha256.json').read_text())
    assert old.sha(old.JOB/'runtime-sha256.json')==plan['runtime_inventory_sha256']
    assert all(old.sha(old.RUNTIME/k)==v for k,v in inventory.items())
    assert old.sha(PREVIOUS/'pilot.py')==plan['helper_sha256']
    assert old.sha(PASSED/'results.json')==plan['prior_passed_results_sha256']
    assert old.sha(PASSED/'plan.json')==plan['prior_passed_plan_sha256']
def prepare():
    assert not (ROOT/'plan.json').exists(),'Do not overwrite an existing plan'
    space();status('preparing')
    p=json.loads((PREVIOUS/'plan.json').read_text());prior=json.loads((PASSED/'results.json').read_text())
    prior_plan=json.loads((PASSED/'plan.json').read_text())
    assert SPP+DELTA==TARGET and DELTA==64*(767+1)
    report=json.loads((old.SOURCE/'adaptive_reference_report.json').read_text())
    commands=json.loads((old.SOURCE/'manifest.json').read_text())['commands']
    config=json.loads(old.PROFILE.read_text());assert (config['width'],config['height'])==(1680,1760)
    before=old.reader(config,ROOT/'baseline')
    excluded={s['scene'] for s in prior['states'] if s['scene'].startswith('veach-ajar-d1-') and s['after']['passed']}
    assert excluded=={'veach-ajar-d1-p06','veach-ajar-d1-p07'}
    # Verify the two already-passed candidates, but do not replace or re-render them.
    prior_candidates=[]
    for s in prior_plan['states']:
        if s['scene'] not in excluded:continue
        for b in s['branches']:
            marker=json.loads((Path(b['folder'])/'complete.json').read_text())
            assert marker['reference_spp']==TARGET
            assert sum(x['spp'] for x in marker['streams'])==TARGET
            for rec in marker['outputs']:
                assert old.sha(rec['path'])==rec['sha256'];prior_candidates.append(rec)
    used={x['seed'] for s in report['states'] for b in s['reference_branches'] for x in b['streams']}
    used.update(b['new_seed'] for s in p['states'] for b in s['branches'])
    veach=Path('/data3/syq/stereo-oidn-veach-reference-pilot-65536-20260916/plan.json')
    if veach.exists():used.update(b['new_seed'] for s in json.loads(veach.read_text())['states'] for b in s['branches'])
    living=Path('/data3/syq/stereo-oidn-living-reference-32768-gpu1-20260916/plan.json')
    if living.exists():used.update(b['new_seed'] for s in json.loads(living.read_text())['states'] for b in s['branches'])
    plan={'created_utc':old.now(),'states':[],'excluded_already_passed':sorted(excluded),'previous_candidates':prior_candidates,
          'source_profile_sha256':p['source_profile_sha256'],'source_capture_sha256':p['source_capture_sha256'],
          'runtime_inventory_sha256':old.sha(old.JOB/'runtime-sha256.json'),'renderer_sha256':p['renderer_sha256'],
          'helper_sha256':old.sha(PREVIOUS/'pilot.py'),'driver_sha256':old.sha(Path(__file__)),
          'before_spp_per_branch':SPP,'supplement_spp_per_branch':DELTA,'after_spp_per_branch':TARGET,
          'merge_weights':[SPP/TARGET,DELTA/TARGET],
          'prior_passed_results_sha256':old.sha(PASSED/'results.json'),'prior_passed_plan_sha256':old.sha(PASSED/'plan.json'),
          'thresholds':config['adaptive_reference'],'gpu_uuid':GPU,'gpu_physical_index':0,'resolution':[1680,1760],
          'formal_replacement':False,'automatic_expansion':False,'training':False}
    check_code(plan)
    selected=sorted([s for s in report['states'] if s['scene_family']=='veach-ajar' and s['scene'] not in excluded],key=lambda s:s['scene'])
    assert len(selected)==14
    for s in selected:
        space();assert s['final_spp_per_seed']==SPP and not s['passed']
        entry={'scene':s['scene'],'previous_audit':s['audits'][-1],'branches':[]}
        for branch in (0,1):
            relative=Path('prepared')/s['scene']/f'reference-{branch}'/'frame_000016'
            source=old.SOURCE/relative;dest=ROOT/'baseline'/relative;dest.mkdir(parents=True)
            marker=json.loads((source/'complete.json').read_text());md=marker['metadata']
            assert md['reference_spp']==SPP and sum(x['spp'] for x in md['reference_streams'])==SPP
            files=[]
            for rec in marker['outputs']:
                f=source/rec['path'];assert f.stat().st_size==rec['size'] and old.sha(f)==rec['sha256']
                shutil.copy2(f,dest/rec['path']);assert old.sha(dest/rec['path'])==rec['sha256']
                files.append({'source':str(f),'baseline':str(dest/rec['path']),'sha256':rec['sha256']})
            seed=before._supplemental_reference_seed({'name':s['scene']},branch,16,SPP,TARGET)
            assert seed not in used;used.add(seed)
            template=next(c['command'] for c in commands if c['log']==str(source/'render.log') and c['returncode']==0)
            folder=ROOT/'supplement'/relative;folder.mkdir(parents=True)
            changes={'--headless':str(folder/'eye_'),'--rng-seed':str(seed),'--samples-per-pixel':'64','--warmup-frames':'767','--accumulation':'on','--devices':'0'}
            cmd=[x for x in template[:-1] if not any(x.startswith(k+'=') for k in changes)]+[k+'='+v for k,v in changes.items()]+template[-1:]
            assert cmd[0]==str(old.RUNTIME/'build/tauray') and '--preset=reference' in cmd
            entry['branches'].append({'branch':branch,'new_seed':seed,'old_streams':md['reference_streams'],'files':files,'folder':str(folder),'relative':str(relative),'command':cmd})
        audit=before._reference_disagreement({'name':s['scene']},16,SPP)
        assert abs(audit['estimated_mean_psnr_asinh']-entry['previous_audit']['estimated_mean_psnr_asinh'])<1e-8
        assert abs(audit['p99_relative_half_difference']-entry['previous_audit']['p99_relative_half_difference'])<1e-10
        entry['baseline_audit_reproduced']=True;plan['states'].append(entry)
        status('preparing',prepared_states=len(plan['states']),total_states=14)
    test=ROOT/'merge-test';test.mkdir()
    a,b,c=[test/n for n in ('a.raw','b.raw','mean.raw')]
    np.ones(16,dtype='<f4').tofile(a);np.full(16,3,dtype='<f4').tofile(b)
    h=old.sha(a);old.runner.Experiment._merge_reference_file(a,b,c,SPP,DELTA)
    assert old.sha(a)==h and np.array_equal(np.fromfile(c,'<f4'),np.full(16,2.5,dtype='<f4'))
    plan['weighted_merge_self_test']='pass';save('plan.json',plan);status('prepared',states=14,completed_jobs=0)
def smoke():
    plan=json.loads((ROOT/'plan.json').read_text());check_code(plan)
    target=ROOT/'gpu0-smoke';target.mkdir()
    template=plan['states'][0]['branches'][0]['command']
    changes={'--headless':str(target/'eye_'),'--warmup-frames':'0','--validation':'on'}
    cmd=[v for v in template[:-1] if not any(v.startswith(k+'=') for k in changes)]+[k+'='+v for k,v in changes.items()]+template[-1:]
    save('gpu0-smoke/command.json',cmd)
    with (target/'render.log').open('w') as log:
        subprocess.run(cmd,cwd=old.RUNTIME,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
    log=(target/'render.log').read_text();assert not any(x in log for x in ('Validation Error','SYNC-HAZARD','VUID-'))
    for eye in (0,1):old.image(target/f'eye_{eye}_0.raw',1680,1760)
    save('gpu0-smoke/result.json',{'passed':True,'spp':64,'finite_nonnegative':True,'validation':True,'gpu_uuid':GPU})
    status('gpu0-smoke-passed',completed_jobs=0)
def execute():
    plan=json.loads((ROOT/'plan.json').read_text());check_code(plan)
    assert old.sha(Path(__file__))==plan['driver_sha256'] and not (ROOT/'results.json').exists()
    assert json.loads((ROOT/'gpu0-smoke/result.json').read_text())['passed']
    config=json.loads(old.PROFILE.read_text());before=old.reader(config,ROOT/'baseline');after=old.reader(config,ROOT/'merged')
    results=[];done=0
    for entry in plan['states']:
        for b in entry['branches']:
            space();folder=Path(b['folder'])
            for rec in b['files']:assert old.sha(rec['baseline'])==rec['sha256']
            # Helper: sequential render, child cleanup on failure, 1h branch timeout,
            # disk check every 5s; all status/log writes redirected to this ROOT.
            old.render(b['command'],folder,entry['scene'],b['branch'],done)
            space();status('merging',scene=entry['scene'],branch=b['branch'],completed_jobs=done)
            outputs=[]
            for eye,rec in enumerate(b['files']):
                extra=folder/f'eye_{eye}_0.raw';old.image(extra,1680,1760)
                out=ROOT/'merged'/b['relative']/extra.name;out.parent.mkdir(parents=True,exist_ok=True);assert not out.exists()
                old.runner.Experiment._merge_reference_file(Path(rec['baseline']),extra,out,SPP,DELTA)
                old.image(out,1680,1760)
                outputs.append({'path':str(out),'sha256':old.sha(out),'baseline_sha256':rec['sha256'],'supplement_sha256':old.sha(extra)})
            old.save(folder/'complete.json',{'reference_spp':TARGET,'streams':b['old_streams']+[{'seed':b['new_seed'],'spp':DELTA}],'outputs':outputs})
            done+=1
        status('auditing',scene=entry['scene'],completed_jobs=done)
        audit=after._reference_disagreement({'name':entry['scene']},16,TARGET)
        result={'scene':entry['scene'],'before':entry['previous_audit'],'after':audit,'psnr_gain_db':audit['estimated_mean_psnr_asinh']-entry['previous_audit']['estimated_mean_psnr_asinh'],'regional_metrics':old.regional_audit(entry,before,after)}
        results.append(result);save('results.partial.json',results)
        status('state-audited',scene=entry['scene'],passed=audit['passed'],completed_jobs=done,completed_states=len(results),passed_states=sum(x['after']['passed'] for x in results))
    for entry in plan['states']:
        for b in entry['branches']:
            for rec in b['files']:assert old.sha(rec['source'])==rec['sha256']
    check_code(plan)
    for rec in plan['previous_candidates']:assert old.sha(rec['path'])==rec['sha256']
    save('results.json',{'completed_utc':old.now(),'states':results,'passed_count':sum(x['after']['passed'] for x in results),'previously_passed_states':plan['excluded_already_passed'],'all_16_passed':all(x['after']['passed'] for x in results),'source_unchanged':True,'formal_replacement':False,'automatic_expansion':False})
    status('complete-awaiting-review',completed_jobs=done,completed_states=14,passed_states=sum(x['after']['passed'] for x in results),previously_passed_states=2)
if __name__=='__main__':
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',TMPDIR=str(ROOT/'tmp'),XDG_CACHE_HOME=str(ROOT/'cache'),DRI_PRIME='pci-0000_d5_00_0',MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE='1',CUDA_VISIBLE_DEVICES=GPU)
    for n in ('tmp','cache'):(ROOT/n).mkdir(exist_ok=True)
    def interrupt(*_):raise KeyboardInterrupt('Veach reference job interrupted')
    signal.signal(signal.SIGTERM,interrupt)
    with (ROOT/'job.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:{'prepare':prepare,'smoke':smoke,'run':execute}[sys.argv[1]]()
        except BaseException as e:status('failed',error=repr(e));raise

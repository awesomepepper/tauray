"""Independent seen-scene/new-noise and seen-scene/new-pose quality tests."""
import os,sys,json,copy,hashlib,shutil,subprocess,importlib.util,datetime,time,fcntl,traceback,csv
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parent
RUNTIME=Path('/data2/syq/stereo-oidn-quest3-d1-small-v1/regeneration-mask-20260914/runtime')
CODE=Path('/data3/syq/stereo-oidn-prepare-gpu1-20260916/code')
REPO=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
TRAIN=Path('/data2/syq/stereo-oidn-quest3-d1-training-mask-fixed-20260916')
SOURCE=Path('/data2/syq/stereo-oidn-quest3-d1-small-v1/formal-capture-single-gpu-mask-fixed-20260914/stereo_oidn_quest3_d1_small_v1')
PROFILE=RUNTIME.parent/'renderer-formal-single-gpu.json'
SUITES={'newnoise':Path('/data1/syq/stereo-oidn-trainscene-newnoise-20260917'),'newpose':Path('/data2/syq/stereo-oidn-trainscene-newpose-20260917')}
GPUS=['GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6','GPU-17b043b5-1d91-1224-f151-ae4faeffe4fc']
FAMILIES=['bathroom','living-room-2','modern-hall','staircase']
MODELS={'PA':'centered-trunk-h4-h2-pa-splat','C':'centered-trunk-h4-h2-compact-splat'}
PY='/data2/syq/envs/stereo-oidn-train/bin/python'
sys.path.insert(0,str(CODE))
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+f'.{os.getpid()}.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)
def record(p):return {'path':str(p),'sha256':sha(p),'bytes':Path(p).stat().st_size}
def module(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def setup():
 assert not (ROOT/'plan.json').exists()
 gen=module('pose_generator',ROOT/'pose_generator.py')
 original=read(PROFILE);capture=read(SOURCE/'stereo_oidn_capture_manifest.json');reports=read(SOURCE/'adaptive_reference_report.json')
 oldstates={s['name']:s for s in capture['scenes']};audits={s['scene']:s for s in reports['states']}
 oldseeds=set(original['seeds'])|set(original['reference_seeds'])
 for s in reports['states']:
  for b in s['reference_branches']:
   oldseeds.update(t['seed'] for t in b['streams'])
 seedsets={'newnoise':[710101,710102,710103,710104],'newpose':[710201,710202,710203,710204]}
 refseeds=[950101,950102]
 assert not oldseeds.intersection(sum(seedsets.values(),[])+refseeds)
 # Midpoints between pre-existing pose specifications; no pose equals a training pose.
 pose_pairs=[(0,1),(0,2),(0,3),(0,4),(5,6),(7,9),(8,10),(14,15)]
 poses=[gen.PoseSpec(**{k:(getattr(gen.POSES[a],k)+getattr(gen.POSES[b],k))*.5 for k in gen.POSES[a].__dict__}) for a,b in pose_pairs]
 assert len(set(tuple(x.__dict__.values()) for x in poses))==8
 assert all(p not in gen.POSES for p in poses)
 checkpoints={}
 for name,mid in MODELS.items():
  src=TRAIN/'formal'/mid/'last.safetensors';dest=ROOT/(name+'.safetensors');assert not dest.exists();shutil.copy2(src,dest)
  from stereo_oidn.io import load_checkpoint
  _,meta=load_checkpoint(dest);assert meta['epoch']==39;checkpoints[name]=record(dest)
 plans={}
 for suite,base in SUITES.items():
  for folder in ['profiles','replays','raw','dataset','quality','logs','tmp','cache']:(base/folder).mkdir(exist_ok=True)
  states=[]
  for index in range(16 if suite=='newnoise' else 8):
   for family in FAMILIES:
    original_scene=next(s for s in original['scenes'] if s['scene_family']==family and s['pose_id']==f'p{index if suite=="newnoise" else 0:02d}')
    scene=copy.deepcopy(original_scene);scene['split']='test'
    if suite=='newnoise':
     replay_path=Path(scene['stereo_camera_replay']);source_replay=read(replay_path);replay=copy.deepcopy(source_replay)
     pose_id=scene['pose_id'];refs=oldstates[scene['name']]['references_by_frame']['16'];audit=audits[scene['name']];assert audit['passed']
     spp=oldstates[scene['name']]['reference_spp_by_frame']['16']
    else:
     pose_id=f'n{index:02d}';scene['name']=f'{family}-d1-{pose_id}';scene['pose_id']=pose_id;scene['pose_index']=16+index
     original_replay=read(scene['stereo_camera_replay']);replay=copy.deepcopy(original_replay)
     _,world=gen.camera_world_matrix(read(scene['path']));units=original_replay['data_classification']['units_per_meter']
     replay['trajectory_id']=f'{family}-independent-newpose-{pose_id}'
     replay['frames']=[gen.rig_frame(world,poses[index],units_per_meter=units,frame_id=f'{family}-{pose_id}-'+('measure' if j==16 else f'warmup-{j:02d}')) for j in range(17)]
     replay['independent_test_pose']={'spec_meters_degrees':poses[index].__dict__,'midpoint_training_pose_ids':[f'p{x:02d}' for x in pose_pairs[index]],'not_used_for_training':True}
     training_views=[read(s['stereo_camera_replay'])['frames'][16] for s in original['scenes'] if s['scene_family']==family]
     assert all(any(abs(a-b)>1e-8 for a,b in zip(replay['frames'][16]['left']['view'],v['left']['view'])) for v in training_views)
     refs=None;audit=None;spp=4096
    rp=base/'replays'/family/(pose_id+'.json');write(rp,replay);scene['stereo_camera_replay']=str(rp)
    cfg=copy.deepcopy(original);cfg.update(name=scene['name'],scenes=[scene],seeds=seedsets[suite],devices=[0],reference_seeds=refseeds if suite=='newpose' else original['reference_seeds'],reference_spp=spp)
    cfg['adaptive_reference']=dict(original['adaptive_reference'],enabled=suite=='newpose',levels=[4096,8192,16384,32768,65536])
    cfg['independent_evaluation']={'suite':suite,'source_split':'train','test_only':True,'never_train_on_this_data':True}
    profile=base/'profiles'/(scene['name']+'.json');write(profile,cfg)
    states.append({'name':scene['name'],'family':family,'pose_id':pose_id,'profile':record(profile),'replay':record(rp),'source_reference_pairs':refs,'source_reference_audit':audit,'reference_spp':spp,'expected_samples':8})
  plans[suite]={'root':str(base),'physical_gpu':0 if suite=='newnoise' else 1,'gpu_uuid':GPUS[0 if suite=='newnoise' else 1],'states':states,'state_count':len(states),'expected_samples':len(states)*8,'noisy_seeds':seedsets[suite]}
 runtime_inventory=read(RUNTIME.parent/'runtime-sha256.json')
 assert all(sha(RUNTIME/k)==v for k,v in runtime_inventory.items())
 plan={'created_utc':now(),'suites':plans,'families':FAMILIES,'models':MODELS,'checkpoints':checkpoints,'reference_policy':{'minimum_psnr_asinh':50,'maximum_p99_relative_error':.02,'pixel_stride':16,'newpose_max_spp_per_branch':65536},'source_profile':record(PROFILE),'source_capture':record(SOURCE/'stereo_oidn_capture_manifest.json'),'source_dataset':record(TRAIN/'dataset/dataset_manifest.json'),'runtime_sha256':runtime_inventory,'code_sha256':{str(p.relative_to(CODE)):sha(p) for p in (CODE/'stereo_oidn').glob('*.py')},'driver_sha256':sha(__file__),'evaluation_backend_sha256':sha(ROOT/'evaluation_backend.py'),'pose_generator_sha256':sha(ROOT/'pose_generator.py'),'new_pose_specs':[p.__dict__ for p in poses],'reserve_gib_per_disk':45,'checkpoint_epoch':40,'reference_reuse':'only exact old camera/frame17/config, copied reference bytes; all noisy/AOV/geometry newly generated','test_limitation':'Both are seen-scene tests, not independent unseen-scene generalization. No training or model selection.'}
 write(ROOT/'plan.json',plan)
 print('SETUP',[(k,v['state_count'],v['expected_samples']) for k,v in plans.items()],flush=True)
def environment(suite):
 p=read(ROOT/'plan.json')['suites'][suite];base=Path(p['root']);physical=p['physical_gpu']
 os.environ.update(PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',TMPDIR=str(base/'tmp'),XDG_CACHE_HOME=str(base/'cache'),CUDA_VISIBLE_DEVICES=p['gpu_uuid'],DRI_PRIME=f'pci-0000_d{5+physical}_00_0',MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE='1')
 return p,base
def check(suite):
 plan=read(ROOT/'plan.json');p,base=environment(suite)
 assert sha(__file__)==plan['driver_sha256']
 for rel,h in plan['code_sha256'].items():assert sha(CODE/rel)==h
 for r in [plan['source_profile'],plan['source_capture'],plan['source_dataset'],*plan['checkpoints'].values()]:assert sha(r['path'])==r['sha256']
 assert sha(ROOT/'evaluation_backend.py')==plan['evaluation_backend_sha256']
 free=shutil.disk_usage(base).free;assert free>45*1024**3,f'Less than 45 GiB reserve: {base}'
 return plan,p,base
def capture_state(suite,index):
 plan,p,base=check(suite);s=p['states'][index];cfg=read(s['profile']['path']);scene=cfg['scenes'][0]
 assert sha(s['profile']['path'])==s['profile']['sha256'] and sha(s['replay']['path'])==s['replay']['sha256']
 runner=module('frozen_renderer_runner',RUNTIME/'tools/run_stereo_v21_experiment.py')
 args=runner.make_parser().parse_args(['capture','--profile',s['profile']['path'],'--output-root',str(base/'raw'),'--keep-raw','all'])
 exp=runner.Experiment(args)
 if suite=='newnoise':
  def reuse_reference():
   exp.initialize_manifest()
   for b,pair in enumerate(s['source_reference_pairs']):
    for eye,rec in enumerate(pair):
     assert sha(rec['path'])==rec['sha256'];dest=exp.reference_pair(scene,b,16)[eye];dest.parent.mkdir(parents=True,exist_ok=True)
     if not dest.exists():shutil.copy2(rec['path'],dest)
     assert sha(dest)==rec['sha256']
   write(exp.root/'reference-reuse-audit.json',{'source':s['source_reference_pairs'],'audit':s['source_reference_audit'],'reference_spp':s['reference_spp'],'exact_replay_sha256':s['replay']['sha256']})
  exp.prepare_references=reuse_reference
 exp.capture()
 if suite=='newpose':
  acceptance=read(exp.root/'adaptive_reference_report.json');assert acceptance['complete'] and len(acceptance['states'])==1
  assert all(x['passed'] for x in acceptance['states']),f'New reference did not converge: {s["name"]}'
 from stereo_oidn.capture import discover_capture
 from stereo_oidn.io import write_manifest
 manifest=discover_capture(s['profile']['path'],exp.root,repo=RUNTIME)
 assert len(manifest['samples'])==8
 manifest['independent_test']={'suite':suite,'source_scene_split':'train','new_noisy_seeds':p['noisy_seeds'],'pose_seen_in_training':suite=='newnoise'}
 write_manifest(exp.root/'stereo_oidn_capture_manifest.json',manifest)
 # Every capture starts a new process. Require runtime logs to identify its bound physical GPU.
 for cmd in read(exp.root/'manifest.json')['commands']:
  if cmd.get('returncode',0)!=0:raise RuntimeError(cmd)
 print('CAPTURE PASS',s['name'],flush=True)
def preprocess_state(suite,index):
 import numpy as np
 from stereo_oidn import preprocess as pp
 from stereo_oidn.dataset import verify_dataset_archives
 plan,p,base=check(suite);s=p['states'][index];src=base/'raw'/s['name']/'stereo_oidn_capture_manifest.json';capture=read(src);dest=base/'dataset'/s['name']
 scene=capture['scenes'][0]
 for pair in scene['references_by_frame']['16']:
  for rec in pair:
   path=Path(rec['path']);path=path if path.is_absolute() else src.parent/path
   a=pp.read_raw_rgba(path,1680,1760);assert np.isfinite(a).all() and (a[:3]>=0).all()
 for sample in capture['samples']:
  for eye in ['left','right']:
   path=Path(sample['files'][eye]['beauty']['path']);path=path if path.is_absolute() else src.parent/path
   a=pp.read_exr(path);assert np.isfinite(a).all() and a.max()>0
 def compressed(path,arrays):
  path=Path(path);assert path.resolve().is_relative_to(base/'dataset')
  assert shutil.disk_usage(base).free>47*1024**3
  for key,a in arrays.items():
   if np.issubdtype(a.dtype,np.floating):assert np.isfinite(a).all(),key
  if path.exists():
   with np.load(path,allow_pickle=False) as z:
    assert set(z.files)==set(arrays)
    for k,a in arrays.items():assert z[k].dtype==a.dtype and z[k].shape==a.shape and z[k].tobytes()==a.tobytes()
   return
  path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
  with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
  with np.load(tmp,allow_pickle=False) as z:
   for k,a in arrays.items():assert z[k].dtype==a.dtype and z[k].shape==a.shape and z[k].tobytes()==a.tobytes()
  tmp.replace(path)
 pp._atomic_npz=compressed
 manifest=pp.preprocess_capture(src,dest,verify_hashes=True,repo=REPO)
 result=verify_dataset_archives(manifest);assert result['samples']==8
 write(dest/'verification.json',dict(result,finite=True,lossless=True,utc=now()))
 print('PREPROCESS PASS',s['name'],flush=True)
def quality_state(suite,index):
 plan,p,base=check(suite);s=p['states'][index];manifest=base/'dataset'/s['name']/'dataset_manifest.json'
 ev=module('frozen_evaluation_backend',ROOT/'evaluation_backend.py');ev.ROOT=ROOT;ev.DATA=manifest
 torch=ev.setup_torch();ds=ev.dataset();assert len(ds)==8
 from stereo_oidn.geometry import GeometryBundle
 backends={name:ev.TorchBackend(name) for name in ['PA','C','Official-Weights']};backends['Official-RT']=ev.RTBackend(p['physical_gpu'])
 result=base/'quality'/(s['name']+'.json');rows=[]
 with torch.inference_mode():
  for i in range(len(ds)):
   sample=ds[i];target=torch.as_tensor(sample['target'],device='cuda:0').unsqueeze(0)
   geometry=GeometryBundle(**{k:torch.as_tensor(sample[k],device='cuda:0').unsqueeze(0) for k in ['target_to_source_grid','target_to_source_mask','stereo_safe_mask']})
   coeff=target.new_tensor([.2126,.7152,.0722]).reshape(1,1,3,1,1);lum=(target*coeff).sum(2,keepdim=True);threshold=torch.quantile(lum.flatten(),.99);mask=lum>=threshold
   for name in ev.METHODS:
    if name=='Noisy':pred=torch.as_tensor(sample['color'],device='cuda:0').unsqueeze(0)
    elif name=='Official-RT':pred=torch.from_numpy(backends[name].host(sample)).unsqueeze(0).to('cuda:0')
    else:backends[name].upload(sample);pred=backends[name].resident()
    vals=ev.metrics(pred,target,geometry);err=(pred.double()-target.double()).square();rgbmask=mask.expand_as(target)
    vals.update(highlight_area=float(mask.float().mean()),highlight_mse_share=float(err[rgbmask].sum()/err.sum()),highlight_luminance_ratio=float((pred*coeff).sum(2,keepdim=True)[mask].mean()/lum[mask].mean().clamp_min(1e-12)))
    rows.append({'suite':suite,'method':name,'id':sample['sample_id'],'scene':sample['scene'],'pose':s['pose_id'],'reuse':sample['reuse'],'seed':int(sample['seed']),**vals});del pred
   print('QUALITY',suite,s['name'],i+1,'/8',flush=True)
   del target,geometry,err
 assert len(rows)==40
 write(result,{'complete':True,'utc':now(),'state':s['name'],'dataset_manifest':record(manifest),'rows':rows,'backend_info':{k:v.info for k,v in backends.items()}})
def child(action,suite,index,base):
 command=[PY,'-B','-u',str(__file__),action,suite,str(index)];log=base/'logs'/f'{index:03d}-{action}.log'
 write(log.with_suffix('.command.json'),command)
 with log.open('a') as f:subprocess.run(command,env=os.environ.copy(),stdout=f,stderr=subprocess.STDOUT,check=True)
def combine(suite):
 from stereo_oidn.io import write_manifest
 plan,p,base=check(suite);manifests=[];rows=[]
 for s in p['states']:
  result=read(base/'quality'/(s['name']+'.json'));assert result['complete'];rows+=result['rows']
  mp=Path(result['dataset_manifest']['path']);assert sha(mp)==result['dataset_manifest']['sha256'];m=read(mp)
  for sample in m['samples']:
   for k in ['static_archive','geometry_archive','sample_archive']:
    path=Path(sample[k]['path']);sample[k]['path']=str(path if path.is_absolute() else (mp.parent/path).resolve())
  manifests.append(m)
 m=copy.deepcopy(manifests[0]);m['samples']=[x for a in manifests for x in a['samples']]
 for key in ['scene_assignment','capture_scene_assignment']:m['split_policy'][key]={k:v for a in manifests for k,v in a['split_policy'][key].items()}
 m['geometry_coverage']={k:v for a in manifests for k,v in a['geometry_coverage'].items()}
 exact=m['geometry_contract']['exact_center_available'];exact['per_scene']={k:v for a in manifests for k,v in a['geometry_contract']['exact_center_available']['per_scene'].items()};exact['all']=all(exact['per_scene'].values())
 m['independent_test']={'suite':suite,'all_source_scenes_are_training_scenes':True,'test_only':True,'source_manifests':[record(base/'dataset'/s['name']/'dataset_manifest.json') for s in p['states']]}
 write_manifest(base/'dataset/dataset_manifest.json',m)
 assert len(m['samples'])==p['expected_samples'] and len(rows)==5*p['expected_samples']
 write(base/'quality.json',rows);write(base/'results.json',{'complete':True,'utc':now(),'states':len(p['states']),'samples':p['expected_samples'],'method_sample_rows':len(rows),'quality':record(base/'quality.json'),'dataset':record(base/'dataset/dataset_manifest.json')})
 summarize()
def summarize():
 metrics=['rmse','psnr','pu_ms_ssim','residual_bce_safe','mae','mse','pu_l1','highlight_mse_share','highlight_luminance_ratio']
 summaries=[];per_scene=[]
 for suite,base in SUITES.items():
  if not (base/'results.json').exists():continue
  rows=read(base/'quality.json')
  for reuse in ['off','on','all']:
   for method in ['Noisy','Official-RT','Official-Weights','PA','C']:
    sc=[]
    for scene in FAMILIES:
     vals=[x for x in rows if x['scene']==scene and x['method']==method and (reuse=='all' or x['reuse']==reuse)]
     mean={k:sum(x[k] for x in vals)/len(vals) for k in metrics};sc.append(mean);per_scene.append(dict(suite=suite,reuse=reuse,method=method,scene=scene,pairs=len(vals),**mean))
    summaries.append(dict(suite=suite,reuse=reuse,method=method,**{k:sum(x[k] for x in sc)/4 for k in metrics}))
 for name,rows in [('quality-summary.csv',summaries),('quality-per-scene.csv',per_scene)]:
  if rows:
   with (ROOT/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 complete=all((b/'results.json').exists() for b in SUITES.values())
 text=['# 训练场景上的独立新噪声 / 新姿态质量测试','',f'状态：{"全部完成" if complete else "部分完成，非最终结果"}。原训练数据和 checkpoint 未修改。','',
 'PA/C 固定使用第 40 轮 last；不按本次测试选模。Official-RT 为 OIDN 2.5.1 原生 CUDA High/HDR/cleanAux、内置权重及默认自动缩放；Official-Weights 为未训练 Mono + 同一官方 Balanced TZA。','',
 '原姿态新噪声：4 场景 × 16 姿态 × 4 新种子 × reuse off/on =512 组；仅复用完全匹配姿态的 reference。新姿态新噪声：4 场景 × 8 未训练姿态 × 4 新种子 × reuse off/on =256 组，重新生成 reference 并通过独立双种子收敛检查。每眼 1680×1760，预热16帧，采集第17帧，每个 noisy 从新进程/新 ReSTIR 历史开始。','',
 '以下为四场景等权均值；HDR PSNR 的逐样本峰值=max(1,max(abs(reference)))，RMSE 为逐样本 RMSE 的均值；PU2 MS-SSIM 为项目 7×7 五尺度实现；双目误差为 stereo-safe 对应点上的左右眼残差 L1。高亮依 reference 亮度99分位数，包含并列值；详细比例在逐状态记录。','',
 '| 测试 | reuse | 方法 | HDR RMSE ↓ | HDR PSNR dB ↑ | PU2 MS-SSIM ↑ | 双目残差 L1 ↓ |','|---|---|---|---:|---:|---:|---:|']
 for r in summaries:text.append(f"| {r['suite']} | {r['reuse']} | {r['method']} | {r['rmse']:.6f} | {r['psnr']:.3f} | {r['pu_ms_ssim']:.6f} | {r['residual_bce_safe']:.6f} |")
 text+=['','这是已见场景的新噪声/局部新视角测试，不能替代未见场景泛化测试。原训练噪声种子与本次种子互斥，姿态规划和哈希在 plan.json。没有为了降低测试损失修改曝光或 reference。','', '每状态 RAW、NPZ 验证及质量结果分别保存在两个数据盘测试目录；原有训练数据保持不动。']
 (ROOT/'REPORT.md').write_text('\n'.join(text)+'\n')
 if complete:write(ROOT/'complete.json',{'utc':now(),'suites':{k:record(v/'results.json') for k,v in SUITES.items()},'report':record(ROOT/'REPORT.md')})
def worker(suite):
 plan,p,base=check(suite)
 with (base/'worker.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  def status(stage,**kw):write(base/'status.json',dict(stage=stage,utc=now(),suite=suite,physical_gpu=p['physical_gpu'],total_states=p['state_count'],**kw))
  try:
   for i,s in enumerate(p['states']):
    done=base/'quality'/(s['name']+'.json')
    if done.exists() and read(done).get('complete'):continue
    for action in ['capture','preprocess','quality']:
     status(action,state=s['name'],state_index=i,completed_states=i)
     child(action,suite,i,base)
    status('state-complete',state=s['name'],completed_states=i+1)
   combine(suite);status('complete',completed_states=p['state_count'],samples=p['expected_samples'])
  except BaseException as e:
   status('failed',error=repr(e),traceback=traceback.format_exc());raise
if __name__=='__main__':
 action=sys.argv[1]
 if action=='setup':setup()
 elif action=='worker':worker(sys.argv[2])
 elif action=='capture':capture_state(sys.argv[2],int(sys.argv[3]))
 elif action=='preprocess':preprocess_state(sys.argv[2],int(sys.argv[3]))
 elif action=='quality':quality_state(sys.argv[2],int(sys.argv[3]))
 elif action=='summarize':summarize()

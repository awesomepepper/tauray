import os
os.environ['CUDA_VISIBLE_DEVICES']='GPU-e2d175d1-1274-a896-ab0d-9d3323a1ade6'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys,json,importlib.util,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
EVAL=Path('/data2/syq/stereo-oidn-final-eval-20260917-12SSAJ/evaluate.py')
spec=importlib.util.spec_from_file_location('evaluation',EVAL);ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
plan=ev.check();torch=ev.setup_torch()
from stereo_oidn.losses import pu_encode
ds=ev.dataset()
backends={n:ev.TorchBackend(n) for n in ['Official-Weights','PA','C']}
initial='--initial' in sys.argv
if initial:
 from stereo_oidn.train import build_model,_set_seed
 from stereo_oidn.oidn_weights import apply_official_mono_weights
 for name in ['PA','C']:
  _set_seed(20260824,torch)
  fresh,_=build_model(ev.MODELS[name]);apply_official_mono_weights(fresh,ev.WEIGHT)
  backends[name].model=fresh.to('cuda:0').eval()
rows=[]
with torch.inference_mode():
 for i,s in enumerate(ds.samples):
  if s['pose_id']!='p00' or s['seed']!=330001:continue
  data=ds[i];target=torch.as_tensor(data['target'],device='cuda:0').unsqueeze(0).double()
  noisy=torch.as_tensor(data['color'],device='cuda:0').unsqueeze(0).double()
  coeff=torch.tensor([.2126,.7152,.0722],device='cuda:0',dtype=torch.float64).reshape(1,1,3,1,1)
  lum=(target*coeff).sum(2,keepdim=True)
  threshold=torch.quantile(lum.flatten(),.99)
  high=(lum>=threshold).expand_as(target)
  nearblack=(lum<=1e-4).expand_as(target)
  noisy_e2=(noisy-target).square()
  for name in (['PA','C'] if initial else ['Noisy','Official-Weights','PA','C']):
   if name=='Noisy':pred=noisy
   else:
    backends[name].upload(data);pred=backends[name].resident().double()
   assert torch.isfinite(pred).all()
   e2=(pred-target).square();mse=float(e2.mean());delta=e2-noisy_e2
   gain=(pred*target).sum()/pred.square().sum().clamp_min(1e-30)
   corrected_mse=float((gain*pred-target).square().mean())
   row={'id':s['id'],'scene':s['scene'],'reuse':s['reuse'],'method':name,'mse':mse,'rmse':mse**.5,'high_threshold':float(threshold),'high_area_fraction':float(high.double().mean()),'high_mse_share':float(e2[high].sum()/e2.sum()),'high_luminance_ratio':float((pred*coeff).sum(2,keepdim=True)[high[:,:,:1]].mean()/lum[high[:,:,:1]].mean()),'high_signed_rgb_error':float((pred-target)[high].mean()),'high_excess_mse_vs_noisy_share':float(delta[high].sum()/delta.sum()) if abs(float(delta.sum()))>1e-20 else None,'whole_luminance_ratio':float((pred*coeff).sum()/lum.sum()),'oracle_global_gain':float(gain),'oracle_gain_mse_reduction_fraction':1-corrected_mse/mse,'nearblack_area':float(nearblack.double().mean()),'nearblack_mse_share':float(e2[nearblack].sum()/e2.sum()),'target_max':float(target.max()),'target_pu_above_one':float((pu_encode(target)>1).double().mean()),'input_pu_above_one':float((pu_encode(noisy)>1).double().mean())}
   rows.append(row);print(json.dumps(row),flush=True)
   (ROOT/('initial-results.json' if initial else 'results.json')).write_text(json.dumps({'scope':'3 test scenes, p00, seed330001, both reuse modes; diagnostic only, no training changes','fresh_official_initialization':initial,'checkpoint_records':plan['checkpoints'] if not initial else None,'results':rows},indent=2)+'\n')
   if name!='Noisy':del pred
  del data,target,noisy,e2,delta,noisy_e2,high,nearblack,lum
  torch.cuda.empty_cache()
print('COMPLETE',flush=True)

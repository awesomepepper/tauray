import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,time,gc
from pathlib import Path
sys.path.insert(0,'/data3/syq/stereo-oidn-prepare-gpu1-20260916/code')
import torch
import torch.nn.functional as F
torch.set_num_threads(4);torch.set_num_interop_threads(1)
from stereo_oidn import train as tr
from stereo_oidn.dataset import StereoDataset,DatasetFields,stereo_collate_torch
from stereo_oidn.io import load_checkpoint
from stereo_oidn.losses import pu_encode,ms_ssim
root=Path('/data2/syq/stereo-oidn-validation-diagnosis-20260916')
train=Path('/data2/syq/stereo-oidn-quest3-d1-training-mask-fixed-20260916')
meta=json.loads((root/'results.json').read_text())['checkpoints']['best']['metadata']
p=meta['dataset_projection'];contract=meta['input_contract'];mid=meta['model_id']
ds=StereoDataset(train/'dataset/dataset_manifest.json',split='validation',fields=DatasetFields(**{k:frozenset(p[k]) for k in ['static','sample','geometry']}))
i=next(i for i,s in enumerate(ds.samples) if s['scene']=='coffee-maker' and s['pose_id']=='p00' and s['reuse']=='on')
batch=stereo_collate_torch([ds[i]])
rows=[]
for name in ['best','last']:
 model,_=tr.build_model(mid);state,_=load_checkpoint(root/(name+'.safetensors'));model.load_state_dict(state);model.eval()
 value,target,geometry=tr.batch_to_torch(batch,'cpu',contract,geometry_fields=p['batch_geometry'])
 with torch.inference_mode():
  pred=tr._forward_network_aligned(model,mid,value,geometry)
  target_pu=pu_encode(target,peak_luminance=100).clamp_max(1)
  linear=tr.decode_model_output(pred,contract)
  black=(target.amax(2,keepdim=True)==0)
  interior=(F.avg_pool2d(black.flatten(0,1).float(),33,1,16)==1).reshape_as(black)
  row={'model':name,'regions':{}}
  for region,mask in [('black',black),('black_interior',interior),('nonblack',~black)]:
   mask=mask.expand_as(pred)
   row['regions'][region]={'fraction':float(mask.float().mean()),'pu_mean':float(pred[mask].mean()),'pu_abs_error':float((pred-target_pu)[mask].abs().mean()),'linear_mean':float(linear[mask].mean()),'linear_mse':float((linear-target)[mask].square().mean()),'pu_quantiles':torch.quantile(pred[mask],torch.tensor([0.,.1,.5,.9,1.])).tolist()}
  def recon(v):return float(.16*F.l1_loss(v,target_pu)+.84*(1-ms_ssim(v.flatten(0,1),target_pu.flatten(0,1))))
  row['reconstruction']=recon(pred)
  row['oracle_black_reconstruction']=recon(torch.where(black,target_pu,pred))
  row['oracle_nonblack_reconstruction']=recon(torch.where(~black,target_pu,pred))
  rows.append(row);print(json.dumps(row),flush=True)
  (root/'spatial.json').write_text(json.dumps(rows,indent=2)+'\n')
 del model,value,target,geometry,pred,linear,target_pu;gc.collect()

import os,sys,json
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,'/data3/syq/stereo-oidn-prepare-gpu1-20260916/code')
import torch,numpy as np
from pathlib import Path
from stereo_oidn import train as tr
from stereo_oidn.io import load_checkpoint
torch.set_num_threads(2)
root=Path('/data2/syq/stereo-oidn-validation-diagnosis-20260916')
states={n:load_checkpoint(root/(n+'.safetensors'))[0] for n in ['best','last']}
model,_=tr.build_model('centered-trunk-h4-h2-pa-splat');model.eval()
x=torch.zeros(1,2,9,128,128);x[:,:,6:]=.5
def response(state):
 model.load_state_dict(state)
 with torch.inference_mode():
  front=model._encode_front(x);pool1=front['pool1'].flatten(0,1)
  zero=torch.zeros(2,64,*pool1.shape[-2:]);gate=torch.zeros(2,1,*pool1.shape[-2:])
  h2=model._fuse_eye_h2(pool1,zero,gate).unflatten(0,(1,2))
  out,_=model._decode_h2(h2,front,return_debug=False)
  return out[0,0,:,64,64].tolist()
res={'baseline':{n:response(s) for n,s in states.items()},'revert_one_layer_from_last_to_best':{}}
layers=sorted(set(k.rsplit('.',1)[0] for k in states['last'] if k.startswith('mono.')))
for layer in layers:
 patched={k:states['best'][k] if k.startswith(layer+'.') else v for k,v in states['last'].items()}
 res['revert_one_layer_from_last_to_best'][layer]=response(patched)
print(json.dumps(res,indent=2),flush=True)
(root/'black-probe.json').write_text(json.dumps(res,indent=2)+'\n')
manifest=json.loads(Path('/data2/syq/stereo-oidn-quest3-d1-training-mask-fixed-20260916/dataset/dataset_manifest.json').read_text())
stats=[]
for scene in ['bathroom','living-room-2','modern-hall','staircase','coffee-maker','veach-ajar']:
 s=next(s for s in manifest['samples'] if s['scene']==scene and s['pose_id']=='p00')
 with np.load(s['static_archive']['path'],allow_pickle=False) as z: target=z['target']
 stats.append({'scene':scene,'split':s['split'],'black_pixel_fraction':float((target.max(axis=1)==0).mean())})
print(json.dumps(stats),flush=True)
(root/'scene-black-coverage.json').write_text(json.dumps(stats,indent=2)+'\n')

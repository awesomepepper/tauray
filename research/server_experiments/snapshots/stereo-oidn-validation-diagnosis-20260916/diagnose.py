import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys, json, time, shutil, hashlib, gc
from pathlib import Path
ROOT = Path('/data2/syq/stereo-oidn-validation-diagnosis-20260916')
TRAIN = Path('/data2/syq/stereo-oidn-quest3-d1-training-mask-fixed-20260916')
sys.path.insert(0, '/data3/syq/stereo-oidn-prepare-gpu1-20260916/code')
import torch
import torch.nn.functional as F
torch.set_num_threads(8)
torch.set_num_interop_threads(1)
from stereo_oidn import train as tr
from stereo_oidn.dataset import StereoDataset, DatasetFields, stereo_collate_torch
from stereo_oidn.io import load_checkpoint
from stereo_oidn.losses import pu_encode, ms_ssim

config = json.loads((TRAIN/'config/formal-centered-trunk-h4-h2-pa-splat.json').read_text())['training']
manifest = json.loads((TRAIN/'formal/centered-trunk-h4-h2-pa-splat/train_manifest.json').read_text())
projection = manifest['dataset_projection']
fields = DatasetFields(**{k:frozenset(projection[k]) for k in ('static','geometry','sample')})
model_id = config['model_id']
objective = tr._objective(config)
contract = manifest['input_contract']
models = {}
info = {'code':tr.__file__, 'cpu_threads':8, 'history':manifest['history'], 'checkpoints':{}, 'results':[]}
for name in ('best','last'):
    dest = ROOT/(name+'.safetensors')
    if not dest.exists():
        shutil.copy2(TRAIN/'formal'/model_id/(name+'.safetensors'), dest)
    state, meta = load_checkpoint(dest)
    model,_ = tr.build_model(model_id)
    model.load_state_dict(state, strict=True)
    models[name] = model.eval()
    info['checkpoints'][name] = {'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(), 'metadata':meta}
tr._set_seed(config['seed'], torch)
model,_ = tr.build_model(model_id)
info['official_initialization'] = tr.apply_official_mono_weights(model, config['official_initializer']['path'])
models['official'] = model.eval()
def save():
    (ROOT/'results.json').write_text(json.dumps(info, indent=2)+'\n')
save()
print('READY', {k:v['metadata'].get('epoch') for k,v in info['checkpoints'].items()}, flush=True)

def reconstruction(x, target_pu):
    l1 = F.l1_loss(x,target_pu)
    ssim = ms_ssim(x.flatten(0,1),target_pu.flatten(0,1))
    return {'reconstruction':float(.16*l1+.84*(1-ssim)), 'pu_l1':float(l1), 'ms_ssim':float(ssim)}

for split, scene, pose, reuse in [
    ('validation','coffee-maker','p00','on'),
    ('validation','veach-ajar','p00','on'),
    ('validation','coffee-maker','p00','off'),
    ('validation','veach-ajar','p00','off'),
    ('train','bathroom','p00','on'),
    ('train','modern-hall','p00','on'),
    ('validation','coffee-maker','p08','on'),
    ('validation','veach-ajar','p08','on'),
]:
    ds = StereoDataset(config['dataset_manifest'],split=split,verify_hashes=True,geometry_cache_size=1,fields=fields)
    index = next(i for i,s in enumerate(ds.samples) if s['scene']==scene and s['pose_id']==pose and s['reuse']==reuse)
    sample = ds.samples[index]
    batch = stereo_collate_torch([ds[index]])
    for name in ('official','best','last'):
        started=time.time()
        value,target,geometry=tr.batch_to_torch(batch,'cpu',contract,geometry_fields=projection['batch_geometry'],require_geometry_fields=True)
        cached={}
        original=tr._forward_network_aligned
        def capture(*args,**kwargs):
            prediction,debug=original(*args,**kwargs)
            cached['prediction']=prediction
            cached['debug']=debug
            return prediction,debug
        tr._forward_network_aligned=capture
        with torch.inference_mode():
            linear,components=tr._loss_components(objective,models[name],model_id,value,target,geometry,swap_training=False,input_contract=contract,cross_eye_modes=manifest.get('cross_eye_modes'))
            tr._forward_network_aligned=original
            pred=cached['prediction']; debug=cached['debug']; target_pu=pu_encode(target,peak_luminance=100).clamp_max(1)
            row={'sample':sample['id'],'scene':scene,'split':split,'pose':pose,'reuse':reuse,'model':name,'components':{k:float(v) for k,v in components.items()},'output':reconstruction(pred,target_pu),'local_only':reconstruction(debug['local'],target_pu),'linear_mse':float((linear-target).square().mean()),'input_linear_mse':float((batch['color']-target).square().mean()),'gate_mean':float(debug['gate'].mean()),'valid_fraction':float(debug['valid_mask'].mean()),'target_mean':float(target.mean()),'prediction_mean':float(linear.mean()),'pu_outside_0_1':float(((pred<0)|(pred>1)).float().mean()),'finite':bool(torch.isfinite(pred).all()),'seconds':time.time()-started}
            info['results'].append(row); save(); print(json.dumps(row),flush=True)
        del cached,debug,pred,linear,components,value,target,geometry,target_pu
        gc.collect()
    del ds,batch
    gc.collect()
print('COMPLETE',flush=True)

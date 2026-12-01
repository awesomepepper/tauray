"""CPU authentication and strict inference/full-state parity, without CUDA use."""
from mono_ft_pt import *
import unittest
import test_baseline
from evaluate import preflight,DATA

def main():
    torch.set_num_threads(4)
    protected=read(Path(REGISTRY['runtime'])/'audits/protected-before.json')
    assert all(sha(p)==h for p,h in protected.items())
    checked=verify_package();net=load_baseline()
    weights=torch.load(REGISTRY['weights']['path'],map_location='cpu',weights_only=True)
    full=torch.load(PACKAGE/'weights/epoch-0400.training.pth',map_location='cpu',weights_only=True)
    assert full['epoch']==400 and full['step']==48000 and full['scheduler']['last_epoch']==2000
    assert full['config']==weights['config'] and full['initial_sha256']==weights['initial_sha256']
    assert full['model_state'].keys()==weights['model_state'].keys()
    assert all(torch.equal(v,full['model_state'][k]) and torch.isfinite(v).all() for k,v in weights['model_state'].items())
    assert len(net.state_dict())==32 and official.state_hash(net)==REGISTRY['model_sha256']
    suite=unittest.defaultTestLoader.loadTestsFromModule(test_baseline)
    result=unittest.TextTestRunner(verbosity=2).run(suite);assert result.wasSuccessful()
    assert all(sha(p)==h for p,h in protected.items())
    assert not torch.cuda.is_initialized(),'CPU validation must not create a GPU context'
    runtime=Path(REGISTRY['runtime']);ready=preflight(DATA/'raw')
    write(runtime/'audits/evaluation-readiness.json',ready)
    source_files=list(HERE.glob('*.py'))+[HERE/'registry.json',HERE/'env.sh',core_path]
    source_files += list((core_path.parent/'upstream/training').glob('*.py'))
    imports={name:str(module.__file__) for name,module in sys.modules.items()
             if getattr(module,'__file__',None) and str(module.__file__).startswith(str(core_path.parent))}
    source_files += [Path(p) for p in imports.values() if p.endswith('.py')]
    write(runtime/'audits/sources.json',dict(files={str(p):sha(p) for p in source_files},imports=imports))
    write(runtime/'audits/integration.json',dict(complete=True,baseline_id='mono-ft-pt',epoch=400,
        checkpoint=record(REGISTRY['weights']['path']),training_state=record(PACKAGE/'weights/epoch-0400.training.pth'),
        strict_model_state_load=True,tensors=32,model_sha256=official.state_hash(net),full_state_weights_identical=True,
        official_initialization_verified=True,package_files_verified=len(checked),tests=result.testsRun,
        protected_files_unchanged=True,gpu_used=False,gpu_inference_validated=False,real_data_evaluation_completed=False,
        evaluation_ready=ready['complete'],missing_raw_files=len(ready['missing_raw_files']),
        evaluation_input='authenticated linear noisy RAW only; shared noisy-derived exposure; training cache rejected',
        registry=str(HERE/'registry.json'),entry=str(HERE/'evaluate.py')))
    print('MONO-FT-PT REGISTERED: strict CPU load and independent baseline tests passed; GPU/real-data evaluation not performed.',flush=True)

if __name__=='__main__':main()

"""Map actual CUDA correlation IDs to recorded host scopes; never rescale sums."""
import json,importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('original_rt_mapping','/data3/syq/stereo-oidn-rt-scf-fullprofile-20261025/report.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
def parse(path,native=False):
    events=json.loads(Path(path).read_text())['traceEvents']
    scopes=[v for v in events if v.get('cat')=='user_annotation' and v.get('name','').startswith(('h8::','stage::'))]
    runtime={v['args']['correlation']:v for v in events if v.get('cat') in ('cuda_runtime','cuda_driver') and 'correlation' in v.get('args',{})}
    gpu=sorted([v for v in events if v.get('cat') in ('kernel','gpu_memcpy','gpu_memset')],key=lambda v:v['ts'])
    groups={};audit=[];native_map={}
    if native:
        kernels=[v for v in gpu if v['cat']=='kernel' and ('oidn::' in v['name'] or 'cutlass' in v['name'])]
        assert len(kernels)==66,(path,len(kernels))
        for eye in range(2):
            for i,(label,token) in enumerate(old.LABELS):
                k=kernels[eye*33+i];assert token in k['name'],(label,k['name'])
                native_map[id(k)]='rt::'+label
    for k in gpu:
        group=native_map.get(id(k))
        if group is None:
            launch=runtime.get(k.get('args',{}).get('correlation'))
            options=[] if launch is None else [v for v in scopes if v['tid']==launch['tid'] and v['ts']<=launch['ts']<=v['ts']+v['dur']]
            group=min(options,key=lambda v:v['dur'])['name'] if options else 'unattributed'
        groups[group]=groups.get(group,0)+k['dur']/1000
        audit.append(dict(group=group,kind=k['cat'],name=k['name'],ms=k['dur']/1000,correlation=k.get('args',{}).get('correlation')))
    return dict(groups=groups,total_busy_ms=sum(v['dur'] for v in gpu)/1000,gpu_span_ms=(gpu[-1]['ts']+gpu[-1]['dur']-gpu[0]['ts'])/1000 if gpu else 0,activities=len(gpu),audit=audit)
if __name__=='__main__':
    import sys
    for arg in sys.argv[1:]:
        r=parse(arg,'rt-trace' in arg);print(arg,json.dumps({k:v for k,v in r.items() if k!='audit'},indent=2))

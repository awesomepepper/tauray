"""Never rescale kernel sums to unprofiled latency; retain timing scopes."""
import json,re,statistics,csv,time
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
SCENES=['kitchen','bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room']
METHODS=['rt-balanced','scf-h4-wide']
LABELS=[
 ('autoexposure.downsample','AutoexposureDownsample'),('autoexposure.reduce','AutoexposureReduceKernel'),('autoexposure.final','AutoexposureReduceFinal'),
 ('input.process','GPUInputProcess'),('enc_conv0','cutlass'),('enc_conv1','cutlass'),('pool1','GPUPool'),('enc_conv2','cutlass'),('pool2','GPUPool'),
 ('enc_conv3','cutlass'),('pool3','GPUPool'),('enc_conv4','cutlass'),('pool4','GPUPool'),('enc_conv5a','cutlass'),('enc_conv5b','cutlass'),
 ('dec4.upsample','GPUUpsample'),('dec_conv4a.main','cutlass'),('dec_conv4a.skip_add','cutlass'),('dec_conv4b','cutlass'),
 ('dec3.upsample','GPUUpsample'),('dec_conv3a.main','cutlass'),('dec_conv3a.skip_add','cutlass'),('dec_conv3b','cutlass'),
 ('dec2.upsample','GPUUpsample'),('dec_conv2a.main','cutlass'),('dec_conv2a.skip_add','cutlass'),('dec_conv2b','cutlass'),
 ('dec1.upsample','GPUUpsample'),('dec_conv1a.main','cutlass'),('dec_conv1a.skip_add','cutlass'),('dec_conv1b','cutlass'),('dec_conv0','cutlass'),('output.process','GPUOutputProcess')]
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(v) for v in p.read_text().splitlines()]
def mean(xs):return statistics.mean(xs)
def write(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def vkframes(path):
    frames={};current=None
    for line in path.read_text().splitlines():
        m=re.match(r'FRAME (\d+):',line)
        if m:current=int(m[1]);frames[current]={}
        else:
            m=re.match(r'\s*\[([^]]+)\] ([0-9.]+) ms',line)
            if m and current is not None and m[1] not in ('CPU working','CPU waiting'):
                frames[current][m[1]]=frames[current].get(m[1],0.)+float(m[2])
    return frames
def parse_rt(path):
    trace=read(path);ks=sorted([e for e in trace['traceEvents'] if e.get('cat')=='kernel' and ('oidn::' in e['name'] or 'cutlass' in e['name'])],key=lambda e:e['ts'])
    assert len(ks)==66,(path,len(ks))
    assert len({k['args']['stream'] for k in ks})==1,('native filters must be serial on one CUDA stream',path)
    result={};audit=[]
    for eye in range(2):
        for i,(label,token) in enumerate(LABELS):
            k=ks[eye*33+i];assert token in k['name'],(path,eye,i,k['name'])
            result[label]=result.get(label,0.)+k['dur']/1000
            audit.append(dict(eye=eye,index=i,label=label,duration_ms=k['dur']/1000,kernel=k['name'],ts=k['ts'],args=k.get('args')))
    result['kernel_total']=sum(result.values())
    result['kernel_span']=(ks[-1]['ts']+ks[-1]['dur']-ks[0]['ts'])/1000
    result['inter_kernel_gaps']=result['kernel_span']-result['kernel_total']
    assert result['inter_kernel_gaps']>=-1e-4
    (path.parent/(path.stem+'-mapped.json')).write_text(json.dumps(audit,indent=2)+'\n')
    return result
def dumpcsv(name,records):
    if not records:return
    with (P/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def main(partial=False):
    full=[];stage=[];rt=[];render=[];validation=[];raw=[]
    for scene in SCENES:
        for method in METHODS:
            lat=[];details=[];kernels=[];renderer=[]
            for pose in ('p00','p08'):
                d=P/'live'/f'{scene}-{pose}-{method}'
                if not (d/'complete.json').exists():
                    if partial:continue
                    raise AssertionError(('incomplete',d))
                fs=rows(d/'frame-timing.jsonl');ws=rows(d/'worker.jsonl');vs=vkframes(d/'vulkan-timing.log')
                assert len(fs)==len(ws)==66
                if method=='scf-h4-wide':assert read(d/'instrumentation-parity.json')['passed']
                for i in range(16,46):
                    f=fs[i];w=ws[i];v=vs[i];assert f['frame']==w['frame']==i
                    r=dict(scene=scene,pose=pose,method=method,frame=i,frame_ms=f['completed_frame_ms'],
                        render_gpu_ms=sum(v[k] for k in ('scene update','envmap','gbuffer rasterization','restir native left','restir native right','stereo restir v2.1')),
                        prepare_gpu_ms=w['prepare_gpu_ms'],network_gpu_ms=w['network_gpu_ms'],inverse_write_gpu_ms=w['inverse_write_gpu_ms'],
                        display_gpu_ms=v['tonemap (2 viewports)']+v['copy gbuffer'],worker_wall_ms=w['worker_wall_ms'])
                    r['bridge_other_ms']=r['frame_ms']-sum(r[k] for k in ('render_gpu_ms','prepare_gpu_ms','network_gpu_ms','inverse_write_gpu_ms','display_gpu_ms'))
                    lat.append(r);renderer.append(v);raw.append(r)
                # Native trace overhead excluded from external stage measurements.
                details.extend(w for w in ws[46:62 if method=='rt-balanced' else 66])
                if method=='rt-balanced':
                    for i in range(62,66):
                        r=parse_rt(d/f'rt-trace-{i}.json');r['profile_api_event_ms']=ws[i]['network_gpu_ms'];kernels.append(r)
            if not lat:continue
            f=dict(scene=scene,method=method,frames=len(lat),**{k:mean(r[k] for r in lat) for k in ('render_gpu_ms','prepare_gpu_ms','network_gpu_ms','inverse_write_gpu_ms','display_gpu_ms','bridge_other_ms','worker_wall_ms','frame_ms')},frame_p95_ms=float(np.percentile([r['frame_ms'] for r in lat],95)))
            full.append(f)
            for k in details[0]['stages']:
                vals=[r['stages'][k] for r in details]
                stage.append(dict(scene=scene,method=method,stage=k,ms=mean(vals),median_ms=statistics.median(vals),p95_ms=float(np.percentile(vals,95)),samples=len(details),scope='CUDA-event timeline, instrumented pass'))
            for k in renderer[0]:
                render.append(dict(scene=scene,method=method,stage=k,ms=mean(r.get(k,0) for r in renderer),samples=len(renderer)))
            if kernels:
                for k in kernels[0]:rt.append(dict(scene=scene,stage=k,ms=mean(r[k] for r in kernels),median_ms=statistics.median(r[k] for r in kernels),p95_ms=float(np.percentile([r[k] for r in kernels],95)),samples=len(kernels),scope='CUPTI kernel busy time; last four rows are separate totals/diagnostics'))
                validation.append(dict(scene=scene,rt_plain_api_ms=f['network_gpu_ms'],rt_profile_api_ms=mean(r['profile_api_event_ms'] for r in kernels),
                    profiler_delta_percent=(mean(r['profile_api_event_ms'] for r in kernels)/f['network_gpu_ms']-1)*100))
    for name,records in [('fullframe',full),('stages',stage),('rt-kernels',rt),('render-stages',render),('profile-overhead',validation),('raw-latency',raw)]:dumpcsv(name,records)
    complete=len(full)==14 and all(r['frames']==60 for r in full)
    write(P/'results.json',dict(complete=complete,fullframe=full,stages=stage,rt=rt,render=render,profiler_overhead=validation,unix=time.time(),
        protocol='reuse-on, RTX A6000 GPU0, 1680x1760/eye, 7 scenes x p00,p08; 16 warmups +30 unprofiled frames/pose/method; then20 instrumented frames (RT last4 with CUPTI). No scaling of measured stage times. RT native shipped library; SCF aligned+encode.'))
    print(json.dumps(dict(complete=complete,fullframe=full,profiler_overhead=validation),indent=2))
if __name__=='__main__':
    import sys
    main('--partial' in sys.argv)

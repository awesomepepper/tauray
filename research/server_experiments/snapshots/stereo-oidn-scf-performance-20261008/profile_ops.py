"""Diagnostic operator breakdown, separate from latency measurements."""
import os,json,gc
from pathlib import Path
import benchmark as q
torch=q.torch
def main():
    assert (q.P/'results.json').exists() and (q.SCF/'PAUSED').exists()
    assert os.environ['CUDA_VISIBLE_DEVICES']==q.UUID
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    result={};sample=q.b.read(q.BASE/'config/test-on.json')['samples'][0]
    with torch.inference_mode():
      for name in q.NAMES:
        net,source=q.model(name)
        x,g,pg,gg,sg,noisy,alb,nrm,target,exposure=q.prepare(sample)
        def core():
            with torch.autocast('cuda',dtype=torch.float16):return q.prepared_forward(net,name,x,pg,sg)
        for _ in range(12):y=core()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True,with_flops=True) as prof:
            y=core()
            torch.cuda.synchronize()
        rows=[];conv_flops=0
        for e in prof.key_averages():
            if e.key=='aten::conv2d':conv_flops+=e.flops
            if str(e.device_type)!='DeviceType.CPU':continue
            us=e.self_device_time_total
            if us>0:rows.append(dict(op=e.key,self_gpu_ms_per_pair=us/1000,count_per_pair=e.count))
        rows.sort(key=lambda x:-x['self_gpu_ms_per_pair'])
        total=sum(r['self_gpu_ms_per_pair'] for r in rows)
        conv=sum(r['self_gpu_ms_per_pair'] for r in rows if 'cudnn_convolution' in r['op'])
        result[name]=dict(total_profiled_gpu_kernel_ms=total,convolution_ms=conv,convolution_fraction=conv/total,conv_gflops_per_pair=conv_flops/1e9,operators=rows,source=source)
        q.b.write(q.P/'profile.json',dict(complete=False,results=result))
        print(name,'profiled kernels',round(total,3),'conv',round(conv,3),'fraction',round(conv/total,3),flush=True)
        del core,net,x,g,pg,gg,sg,noisy,alb,nrm,target,y,prof;gc.collect();torch.cuda.empty_cache()
    q.b.write(q.P/'profile.json',dict(complete=True,layout='nchw',results=result,note='diagnostic profiler timings; not used as latency ranking'))
if __name__=='__main__':main()

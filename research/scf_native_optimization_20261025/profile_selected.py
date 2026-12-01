from experiment import *
@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--variant',default='aligned',choices=['aligned','aligned+encode','split-pad','split-pad+outer']);args=parser.parse_args()
    old.setup();assert (P/'training-paused.json').exists()
    x,g,exp,target,s=old.sample();net=old.model()
    adapter=old.Staged(net,packed_gather=True,batched_fusion=True,compile_parts=True)
    tail=aligned.AlignedDecoderTail(net.mono) if args.variant.startswith('aligned') else tails.FusedDecoderTail(net.mono,split=True,padded=True)
    adapter.fn_h1=tail
    if args.variant=='split-pad+outer':
        extra=blocks.FusedBlocks(net.mono);adapter.fn_encode=extra.encode;adapter.fn_h2=extra.decode_h2
    elif args.variant=='aligned+encode':
        extra=blocks.FusedBlocks(net.mono);adapter.fn_encode=extra.encode
    def fn():
        with torch.autocast('cuda',dtype=torch.float16):return adapter(x,g)
    for _ in range(10):fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as profile:
        for _ in range(3):fn()
        torch.cuda.synchronize()
    profile.export_chrome_trace(str(P/'selected-profile.json'))
    operators=[]
    for event in profile.key_averages():
        if any(s in event.key for s in ('cudnn','convolution','copy','cat','relu')):
            operators.append(dict(name=event.key,count=event.count,self_cpu_us=event.self_cpu_time_total,self_device_us=event.self_device_time_total,device_us=event.device_time_total))
    kernels=[dict(name=e.name,device_us=e.device_time_total) for e in profile.events() if str(e.device_type).endswith('CUDA')]
    write(P/'profile-summary.json',dict(complete=True,variant=args.variant,iterations=3,operators=operators,kernels=kernels,
        note='Profiler adds overhead. These times are diagnostic only, not the performance comparison.'))
    print(json.dumps(operators,indent=2),flush=True)
if __name__=='__main__':main()

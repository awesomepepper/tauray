from experiment import *
@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--blocks',default='none',choices=['baseline','aligned','aligned-encode','none','encode','h2','outer']);a=p.parse_args()
    old.setup();assert (P/'training-paused.json').exists()
    x,geo,exp,target,s=old.sample();net=old.model()
    adapter=old.Staged(net,packed_gather=True,batched_fusion=True,compile_parts=True,cache_constants=True)
    if a.blocks!='baseline':adapter.fn_h1=aligned.AlignedDecoderTail(net.mono) if a.blocks.startswith('aligned') else tails.FusedDecoderTail(net.mono,split=True,padded=True)
    extra=blocks.FusedBlocks(net.mono)
    if a.blocks in ('encode','outer','aligned-encode'):adapter.fn_encode=extra.encode
    if a.blocks in ('h2','outer'):adapter.fn_h2=extra.decode_h2
    def fn(ev=None):
        with torch.autocast('cuda',dtype=torch.float16):return adapter(x,geo,ev)
    for _ in range(10):y=fn()
    eager_metrics=metric(y,target,exp)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):y=fn()
    torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=fn()
    replay=timed(graph.replay);graph.replay();torch.cuda.synchronize()
    graph_metrics=metric(out,target,exp)
    assert all(abs(eager_metrics[k]-graph_metrics[k])<v for k,v in (('hdr_rmse',max(1e-5,eager_metrics['hdr_rmse']*.001)),('psnr',.01),('ssim',.0001)))
    # Incoming prepared GPU buffers, separate from captured stable addresses.
    fields=['grid','valid','center_depth','visibility'];level=geo.levels[4]
    incoming=x.clone();incoming_geo={k:getattr(level,k).clone() for k in fields}
    def with_copy():
        x.copy_(incoming)
        for k in fields:getattr(level,k).copy_(incoming_geo[k])
        graph.replay()
    copy_time=timed(with_copy)
    incoming.mul_(.98);incoming_geo['visibility'].mul_(.8);incoming_geo['grid'].add_(.0001)
    with_copy();torch.cuda.synchronize();changed=out.clone();eager=fn()
    dynamic_rmse=float((changed.float()-eager.float()).square().mean().sqrt())
    assert dynamic_rmse<.001 and bool(torch.isfinite(changed).all())
    write(P/f'graph-{a.blocks}.json',dict(complete=True,blocks=a.blocks,sample=s['id'],replay=replay,replay_with_gpu_buffer_copy=copy_time,
          metrics=graph_metrics,eager_metrics=eager_metrics,dynamic_input_geometry_rmse=dynamic_rmse,
          note='Single kitchen p00; buffers contain already prepared GPU tensors. No online geometry/preprocessing/render time included.'))
    print(json.dumps(dict(replay_ms=replay['mean']['gpu_ms'],with_copy_ms=copy_time['mean']['gpu_ms'],dynamic_rmse=dynamic_rmse)),flush=True)
if __name__=='__main__':main()

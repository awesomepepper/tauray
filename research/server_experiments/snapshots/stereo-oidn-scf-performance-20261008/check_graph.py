import benchmark as q
torch=q.torch
def main():
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    with torch.inference_mode():
        net,_=q.model('scf-on');s=q.b.read(q.BASE/'config/test-on.json')['samples'][16]
        x,g,pg,gg,sg,noisy,alb,nrm,target,exposure=q.prepare(s)
        net.to(memory_format=torch.channels_last)
        def fn():
            packed=torch.cat((q.b.PUTransferFunction().forward(noisy*exposure),alb.clamp(0,1),nrm.clamp(-1,1)*.5+.5),1).half().contiguous(memory_format=torch.channels_last)
            with torch.autocast('cuda',dtype=torch.float16):y=q.prepared_forward(net,'scf-on',packed[None],pg,sg)
            return q.b.PUTransferFunction().inverse(y[0].float().clamp(min=0))/exposure
        for _ in range(12):ref=fn()
        torch.cuda.synchronize();ref=ref.clone()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):out=fn()
        def quality(y):
            a=q.ev.transform_feature(y,'hdr','srgb',1.);b=q.ev.transform_feature(target,'hdr','srgb',1.)
            return sum(float(q.ev.compare_images(a[i:i+1],b[i:i+1],'psnr')) for i in range(2))/2
        records=[]
        for i in range(3):
            eager=fn();graph.replay();torch.cuda.synchronize()
            pu=lambda y:q.b.PUTransferFunction().forward(y*exposure)
            records.append(dict(eager_repeat=q.difference(eager,ref),graph_hdr=q.difference(out,eager),
                graph_pu=q.difference(pu(out),pu(eager)),eager_psnr=quality(eager),graph_psnr=quality(out)))
        q.b.write(q.P/'graph-diagnostic.json',dict(sample=s['id'],records=records))
        print(records,flush=True)
if __name__=='__main__':main()

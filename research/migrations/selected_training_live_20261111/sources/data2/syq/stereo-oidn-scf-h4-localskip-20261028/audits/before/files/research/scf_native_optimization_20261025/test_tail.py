from experiment import *
@torch.inference_mode()
def main():
    old.setup();net=old.model();torch.manual_seed(20261025)
    outputs=[]
    for shape in [(2,64,16,24),(2,64,17,23)]:
        h2=torch.rand(shape,device='cuda',dtype=torch.float16)
        raw=torch.rand(shape[0],9,shape[2]*2,shape[3]*2,device='cuda',dtype=torch.float16)
        with torch.autocast('cuda',dtype=torch.float16):ref=net.mono.decode_h2_to_output_compact(h2,raw)
        for split,padded in ((False,False),(False,True),(True,False),(True,True)):
            fn=tails.FusedDecoderTail(net.mono,split=split,padded=padded)
            with torch.autocast('cuda',dtype=torch.float16):out=fn(h2,raw)
            assert bool(torch.isfinite(out).all())
            torch.testing.assert_close(out,ref,atol=.005,rtol=.005)
            outputs.append(dict(shape=shape,split=split,padded=padded,max_abs=float((out-ref).abs().max()),rmse=float((out.float()-ref.float()).square().mean().sqrt())))
    write(P/'unit-tests.json',dict(complete=True,tests=outputs));print(json.dumps(outputs),flush=True)
if __name__=='__main__':main()

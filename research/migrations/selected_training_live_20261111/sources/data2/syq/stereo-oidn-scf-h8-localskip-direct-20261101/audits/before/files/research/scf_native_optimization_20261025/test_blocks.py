from experiment import *
@torch.inference_mode()
def main():
    old.setup();net=old.model();torch.manual_seed(20261025);f=blocks.FusedBlocks(net.mono);results=[]
    with torch.autocast('cuda',dtype=torch.float16):
        x=torch.rand(1,2,9,64,96,device='cuda',dtype=torch.float16)
        a=net._encode_front(x);b=f.encode(x)
        for k in a:
            torch.testing.assert_close(a[k],b[k],atol=.005,rtol=.005)
            results.append(dict(stage='encode-'+k,rmse=float((a[k].float()-b[k].float()).square().mean().sqrt())))
        v=torch.rand(1,48,16,32,device='cuda',dtype=torch.float16)
        a=net.mono.run_pool2_to_h4_compact(v);b=f.trunk(v)
        try:
            torch.testing.assert_close(a,b,atol=.005,rtol=.005)
            close=True
        except AssertionError:close=False
        results.append(dict(stage='trunk',pointwise_close=close,rmse=float((a.float()-b.float()).square().mean().sqrt()),max_abs=float((a-b).abs().max())))
        v=torch.rand(2,128,32,48,device='cuda',dtype=torch.float16)
        a=torch.relu(net.mono.dec_conv2b(torch.relu(net.mono.dec_conv2a(v))));b=f.decode_h2(v)
        torch.testing.assert_close(a,b,atol=.005,rtol=.005)
        results.append(dict(stage='h2',pointwise_close=True,rmse=float((a.float()-b.float()).square().mean().sqrt())))
    write(P/'unit-blocks.json',dict(complete=True,tests=results));print(json.dumps(results),flush=True)
if __name__=='__main__':main()

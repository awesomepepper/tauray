"""Paired CUDA-event comparison of epilogue width, keeping FP32 accumulation."""
import ctypes as C
import fcntl
import json
import statistics
from pathlib import Path
import torch as t

ROOT = Path(__file__).resolve().parents[4]

@t.inference_mode()
def main():
    lock = (ROOT/'outputs/gpu-benchmark.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    t.set_num_threads(4)
    t.manual_seed(20261111)
    libs = {}
    for name, path in [('baseline', 'build/sm89/native.so'), ('vector8', 'build/scf-common-opt-vector8/native.so')]:
        lib = C.CDLL(str(ROOT/path))
        lib.scf_conv.argtypes = [C.c_void_p]*4 + [C.c_int]*7 + [C.c_void_p]*2
        lib.scf_conv.restype = C.c_int
        libs[name] = lib
    ws = t.empty(1024*1024, dtype=t.uint8, device='cuda')
    shapes = json.loads((ROOT/'outputs/seven-scenes-rtx4090/kitchen-p00-scf-h16-on/convolution-tuning.json').read_text())['shapes']
    results = []
    for item in shapes:
        n, ci, h, w, co = item['shape']
        x = t.randn(n,ci,h,w,device='cuda',dtype=t.float16).contiguous(memory_format=t.channels_last)
        weight = (t.randn(co,ci,3,3,device='cuda',dtype=t.float16)*.02).contiguous(memory_format=t.channels_last)
        bias = t.randn(co,device='cuda',dtype=t.float16)*.01
        outputs = {k:t.empty(n,co,h,w,device='cuda',dtype=t.float16,memory_format=t.channels_last) for k in libs}
        for tile in (0,1,2):
            def run(name):
                rc = libs[name].scf_conv(x.data_ptr(),weight.data_ptr(),bias.data_ptr(),outputs[name].data_ptr(),n,h,w,ci,co,tile,int(co!=8),ws.data_ptr(),t.cuda.current_stream().cuda_stream)
                assert rc == 0, rc
            times = {k:[] for k in libs}
            for repeat in range(28):
                for name in (list(libs) if repeat%2==0 else list(libs)[::-1]):
                    a=t.cuda.Event(enable_timing=True);b=t.cuda.Event(enable_timing=True)
                    a.record();run(name);b.record();b.synchronize()
                    if repeat>=8:times[name].append(a.elapsed_time(b))
            exact = t.equal(outputs['baseline'], outputs['vector8'])
            row=dict(shape=item['shape'],tile=tile,exact=exact,median_ms={k:statistics.median(v) for k,v in times.items()},samples_ms=times)
            assert exact, row
            results.append(row)
            print({k:v for k,v in row.items() if k!='samples_ms'},flush=True)
        del x, weight, bias, outputs
        t.cuda.empty_cache()
    (ROOT/'outputs/scf-common-opt-20261111/vector8-probe.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__':main()

"""Matched canvas-cost benchmark, no training or checkpoint mutation.

Four variants: H4->H2 / H4->H4 x narrow / WideCanvas.
Same trained SCF-on weights, resident real inputs, NCHW FP16 and FP32 geometry.
CUDA events cover every op in the selected scope, including memory traffic.
MACs count actual Conv2d executions separately, never pretend to count bandwidth.
"""
import os, sys, json, time, math, gc, statistics, importlib.util, subprocess
from pathlib import Path
P = Path(__file__).resolve().parent
RUN = Path("/data2/syq/stereo-oidn-scf-h4-20261020")
OLD = Path("/data2/syq/stereo-oidn-scf-20261008")
sys.path.insert(0,str(RUN/"on"))
import common as c
import torch
import numpy as np
from stereo_oidn.scf_model import StereoCenterFusionOIDN as OriginalH2
from stereo_oidn.scf_h4_model import H4ReturnStereoCenterFusionOIDN as OriginalH4
from stereo_oidn.scf_legacy_model import StereoCenterFusionOIDN as Legacy
from stereo_oidn.scf_geometry import SCFGeometry, SCFLevel
UUID = "GPU-9b007ef7-fb93-d395-3913-b87617b626b3"
def benchmark_module(filename):
    name="stereo_oidn.perf_"+filename.removesuffix(".py")
    spec=importlib.util.spec_from_file_location(name,P/"code"/filename)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module
StereoCenterFusionOIDN=benchmark_module("scf_model.py").StereoCenterFusionOIDN
H4ReturnStereoCenterFusionOIDN=benchmark_module("scf_h4_model.py").H4ReturnStereoCenterFusionOIDN
assert os.environ.get("CUDA_VISIBLE_DEVICES") == UUID
torch.set_num_threads(4)
torch.cuda.set_device(0)
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
spec = importlib.util.spec_from_file_location("matched_eval",c.BASE/"evaluation-20260923/evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
def telemetry():
    return subprocess.check_output(["nvidia-smi",
        "--query-gpu=uuid,name,pstate,temperature.gpu,clocks.sm,clocks.mem,power.draw,power.limit,utilization.gpu,memory.used",
        "--format=csv,noheader"],text=True)
def paused():
    assert (RUN/"PAUSED").exists() and (RUN/"PAUSE_AFTER_EPOCH").exists()
    assert c.read(RUN/"queue-status.json")["stage"] == "paused_after_epoch"
def stats(v):
    return dict(median_ms=float(np.median(v)),mean_ms=float(np.mean(v)),
                p95_ms=float(np.percentile(v,95)),n=len(v))
def measure(fn,n=10):
    start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    gpu,wall = [],[]
    for _ in range(n):
        t = time.perf_counter()
        start.record()
        y = fn()
        end.record()
        end.synchronize()
        gpu.append(start.elapsed_time(end))
        wall.append((time.perf_counter()-t)*1000)
    return gpu,wall
def delta(a,b):
    d = a.float()-b.float()
    return dict(max_abs=float(d.abs().max()),rmse=float(d.square().mean().sqrt()))
def conv_macs(model,x,g):
    rows=[];hooks=[]
    def callback(name):
        def count(module,inputs,out):
            mac = out.numel()*(module.in_channels//module.groups)*math.prod(module.kernel_size)
            if name.startswith("source_importance"):group="source_importance"
            elif name.startswith("center_fusion"):group="center_fusion"
            elif name.split(".")[-1] in ("enc_conv3","enc_conv4","enc_conv5a","enc_conv5b",
                                        "dec_conv4a","dec_conv4b","dec_conv3a","dec_conv3b"):group="center_trunk"
            else:group="native_eye_encoder_decoder"
            rows.append(dict(module=name,group=group,output_shape=list(out.shape),mac=mac))
        return count
    for name,m in model.named_modules():
        if isinstance(m,torch.nn.Conv2d):hooks.append(m.register_forward_hook(callback(name)))
    with torch.autocast("cuda",dtype=torch.float16):model(x,g)
    for h in hooks:h.remove()
    groups={k:sum(r["mac"] for r in rows if r["group"]==k)/1e9 for k in {r["group"] for r in rows}}
    return dict(gmac=sum(r["mac"] for r in rows)/1e9,groups_gmac=groups,convolutions=rows)
def geometry(sample,index,wide):
    if wide:
        arrays={k:v[None].cuda().float() for k,v in c.load_geometry(sample,index).items()}
        return c.geometry_bundle(arrays,(1760,1680))
    directory=Path("/data1/syq/stereo-oidn-scf-20261008/geometry")/index[sample["id"]]["key"]
    levels={s:SCFLevel(*(torch.from_numpy(np.load(directory/f"{s}_{f}.npy"))[None].cuda().float()
               for f in ("grid","valid","center_depth","visibility"))) for s in (2,4)}
    # The WideCanvas implementation with zero padding is checked against Legacy.
    return SCFGeometry(levels,(1760,1680),center_size=(1760,1680))
def main():
    paused()
    for name in ("logs","tmp","cache","results"):(P/name).mkdir(parents=True,exist_ok=True)
    assert not (P/"results/summary.json").exists()
    meta=c.read(OLD/"results/scf-on/milestones/epoch-2000.json")
    cp=Path(meta["checkpoint"]);assert c.sha(cp)==meta["checkpoint_sha256"]
    saved=torch.load(cp,map_location="cpu",weights_only=True)
    state={k.removeprefix("network."):v for k,v in saved["model_state"].items()}
    nets={}
    for name,cls in (("h4-h2-narrow",StereoCenterFusionOIDN),("h4-h2-wide",StereoCenterFusionOIDN),
                     ("h4-h4-narrow",H4ReturnStereoCenterFusionOIDN),("h4-h4-wide",H4ReturnStereoCenterFusionOIDN)):
        net=cls()
        net.load_state_dict(state,strict=True)
        nets[name]=net.cuda().half().eval()
        nets[name]._canvas_ratio=torch.tensor(
            (2704/1680 if name.endswith("wide") else 1.,1.),device="cuda",dtype=torch.float32)
    mf,_=c.cohort("newnoise")
    source=c.read(mf)["samples"]
    samples=[min((s for s in source if s["scene"]==scene),key=lambda s:s["id"])
             for scene in ("bathroom","modern-hall","living-room")]
    wi=c.read(RUN/"on/geometry-index.json")["samples"]
    ni=c.read(OLD/"geometry-index.json")["samples"]
    protocol=dict(
        checkpoint=c.record(cp),same_weights=True,gpu=UUID,python=sys.executable,
        torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
        pair_batch=1,eye_shape_hw=[1760,1680],narrow_hw=[1760,1680],wide_hw=[1760,2704],
        precision="FP16 weights/input with autocast; FP32 geometric transfers",layout="NCHW",
        train_paused_epoch=c.read(RUN/"on/results/scf-h4-on/status.json")["epoch"],
        samples=[s["id"] for s in samples],repetitions=30,blocks=3,warmups=8,
        core="GPU PU input + prepared geometry -> PU stereo output; debug disabled",
        pipeline="GPU raw color/albedo/normal + provided shared exposure + prepared geometry -> HDR stereo output",
        included="all model conv, splat/scatter, gather, upsample, elementwise ops, casts, tensor allocation, device memory traffic",
        excluded=["disk IO","host/device copies","CPU autoexposure","depth/camera geometry generation","display tonemap","metrics"],
        graph="CUDA Graph replay of unchanged eager operators; no torch.compile or custom fusion",
        benchmark_only_change="Preallocate fixed 2-element canvas ratio on GPU, identical for eager and graph; original training sources untouched",
        graph_copy=c.read(P/"graph-copy.json"),
        mac_convention="Conv2d multiply-accumulates only, bias excluded; 1 MAC = 2 FLOPs",
        source_hashes={str(p):c.sha(p) for p in [Path(__file__),RUN/"code/stereo_oidn/scf_model.py",
                   RUN/"code/stereo_oidn/scf_h4_model.py",RUN/"code/stereo_oidn/models.py"]},
        telemetry_before=telemetry())
    c.write(P/"protocol.json",protocol)
    allrows=[]
    with torch.inference_mode():
      for sample in samples:
        paused()
        print("LOAD",sample["id"],flush=True)
        x,unused,noisy,target,exposure,_=ev.load_sample(sample,{})
        del unused,target
        with np.load(sample["sample_archive"]["path"]) as z:
            albedo=torch.from_numpy(z["albedo"]).cuda().float()
            normal=torch.from_numpy(z["normal"]).cuda().float()
        geos={"narrow":geometry(sample,ni,False),"wide":geometry(sample,wi,True)}
        legacy=Legacy().cuda().half().eval();legacy.load_state_dict(state,strict=True)
        lg=SCFGeometry(geos["narrow"].levels,(1760,1680),schema="scf-physical-center-v1")
        with torch.autocast("cuda",dtype=torch.float16):
            a=legacy(x,lg);b=nets["h4-h2-narrow"](x,geos["narrow"])
        check=delta(a,b)
        assert check["max_abs"]<.003 and check["rmse"]<5e-4,check
        del legacy,lg,a,b
        rows={}
        for name,net in nets.items():
            g=geos[name.rsplit("-",1)[1]]
            original=(OriginalH2 if name.startswith("h4-h2") else OriginalH4)().cuda().half().eval()
            original.load_state_dict(state,strict=True)
            with torch.autocast("cuda",dtype=torch.float16):
                original_out=original(x,g);copied_out=net(x,g)
            copy_check=delta(original_out,copied_out)
            assert copy_check["max_abs"]<.003 and copy_check["rmse"]<5e-4,copy_check
            del original,original_out,copied_out
            rows[name]=dict(model=name,sample=sample["id"],scene=sample["scene"],
                            macs=conv_macs(net,x,g),timings={},baseline_implementation_check=check,
                            static_constant_hoist_check=copy_check)
        def make(name,scope):
            net=nets[name];g=geos[name.rsplit("-",1)[1]]
            if scope=="core":
                def fn():
                    with torch.autocast("cuda",dtype=torch.float16):return net(x,g)
            else:
                def fn():
                    packed=torch.cat((c.base.PUTransferFunction().forward(noisy*exposure),
                        albedo.clamp(0,1),normal.clamp(-1,1)*.5+.5),1).half()[None]
                    with torch.autocast("cuda",dtype=torch.float16):y=net(packed,g)
                    return c.base.PUTransferFunction().inverse(y[0].float().clamp_min(0))/exposure
            return fn
        for scope in ("core","pipeline"):
            functions={name:make(name,scope) for name in nets}
            for name,fn in functions.items():
                for _ in range(8):y=fn()
                assert torch.isfinite(y).all()
            torch.cuda.synchronize()
            for execution in ("eager","graph"):
                graphs={};outputs={}
                if execution=="graph":
                    for name,fn in functions.items():
                        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(stream):
                            for _ in range(3):warm=fn()
                        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize();del warm
                        graph=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):outputs[name]=fn()
                        graph.replay();torch.cuda.synchronize()
                        expected=fn();torch.cuda.synchronize()
                        if scope=="core":d=delta(outputs[name],expected)
                        else:d=delta(c.base.PUTransferFunction().forward(outputs[name]*exposure),
                                     c.base.PUTransferFunction().forward(expected*exposure))
                        assert d["max_abs"]<.003 and d["rmse"]<5e-4,d
                        rows[name]["timings"].setdefault(scope,{})["graph_correctness_pu"]=d
                        graphs[name]=graph
                        del expected
                values={name:[[],[]] for name in nets}
                for block in range(3):
                    order=list(nets)
                    if block%2:order.reverse()
                    elif block==2:order=order[2:]+order[:2]
                    for name in order:
                        paused()
                        fn=functions[name] if execution=="eager" else graphs[name].replay
                        for _ in range(3):fn()
                        torch.cuda.synchronize()
                        gpu,wall=measure(fn)
                        values[name][0].extend(gpu);values[name][1].extend(wall)
                for name,(gpu,wall) in values.items():
                    rows[name]["timings"].setdefault(scope,{})[execution]=dict(
                        gpu=stats(gpu),wall=stats(wall),gpu_samples_ms=gpu)
                    print("TIMING",sample["scene"],name,scope,execution,stats(gpu),flush=True)
                if graphs:
                    outputs.clear()
                    for graph in graphs.values():graph.reset()
                    graphs.clear()
                    del graph
                    gc.collect();torch.cuda.empty_cache()
            del functions,fn
        for row in rows.values():
            row["telemetry"]=telemetry()
            c.write(P/"results"/f'{sample["scene"]}-{row["model"]}.json',row)
            allrows.append(row)
        del x,noisy,albedo,normal,geos,y,rows
        gc.collect();torch.cuda.empty_cache()
    summary={}
    for name in nets:
        rr=[r for r in allrows if r["model"]==name]
        summary[name]=dict(gmac=rr[0]["macs"]["gmac"],groups_gmac=rr[0]["macs"]["groups_gmac"],timings={})
        assert all(r["macs"]["gmac"]==rr[0]["macs"]["gmac"] for r in rr)
        for scope in ("core","pipeline"):
            summary[name]["timings"][scope]={}
            for execution in ("eager","graph"):
                v=[r["timings"][scope][execution]["gpu"]["median_ms"] for r in rr]
                raw=[t for r in rr for t in r["timings"][scope][execution]["gpu_samples_ms"]]
                summary[name]["timings"][scope][execution]=dict(
                    mean_of_scene_medians_ms=statistics.mean(v),
                    per_scene_medians_ms=v,pooled_p95_ms=float(np.percentile(raw,95)))
    c.write(P/"results/summary.json",dict(complete=True,protocol=protocol,results=summary,
                                      telemetry_after=telemetry(),unix=time.time()))
    print("COMPLETE",json.dumps(summary),flush=True)
if __name__=="__main__":main()

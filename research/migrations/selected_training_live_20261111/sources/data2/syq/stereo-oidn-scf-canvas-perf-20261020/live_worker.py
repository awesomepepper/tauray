"""Online SCF worker: Vulkan external-memory FD, current AOVs, actual cameras.

Experimental latency adapter, not a production optimized engine. No capture
images or cached geometry are used. CUDA synchronization precedes every ack.
"""
import argparse, array, ctypes as C, importlib.util, json, os, socket, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
TRAIN=Path("/data2/syq/stereo-oidn-scf-h4-20261020")
sys.path.insert(0,str(TRAIN/"on"))
import common as c
from stereo_oidn.scf_geometry import geometry_from_ndc_capture
from stereo_oidn.scf_model import StereoCenterFusionOIDN
from stereo_oidn.scf_h4_model import H4ReturnStereoCenterFusionOIDN

class Handle(C.Union):
    _fields_=[("fd",C.c_int),("win32",C.c_void_p*2)]
class ExternalDesc(C.Structure):
    _fields_=[("type",C.c_int),("handle",Handle),("size",C.c_ulonglong),("flags",C.c_uint)]
class BufferDesc(C.Structure):
    _fields_=[("offset",C.c_ulonglong),("size",C.c_ulonglong),("flags",C.c_uint)]
class ExternalArray:
    def __init__(self,fd,meta):
        self.rt=C.CDLL(str(Path(torch.__file__).parent.parent/
            "nvidia/cuda_runtime/lib/libcudart.so.12"))
        self.rt.cudaGetErrorString.restype=C.c_char_p
        def check(status):
            if status:raise RuntimeError(self.rt.cudaGetErrorString(status).decode())
        self.check=check
        desc=ExternalDesc(type=1,handle=Handle(fd=fd),size=meta["allocation_bytes"],flags=1)
        self.external=C.c_void_p()
        check(self.rt.cudaImportExternalMemory(C.byref(self.external),C.byref(desc)))
        pointer=C.c_void_p()
        bd=BufferDesc(0,meta["bytes"],0)
        check(self.rt.cudaExternalMemoryGetMappedBuffer(C.byref(pointer),self.external,C.byref(bd)))
        self.pointer=pointer
        self.__cuda_array_interface__=dict(shape=(meta["bytes"]//4,),strides=None,
            typestr="<f4",data=(pointer.value,False),version=3,stream=1)

def matrix(camera,key,device,dtype=torch.float64):
    return torch.tensor(camera[key],device=device,dtype=dtype).reshape(4,4).T

def reconstruct(depth,camera):
    """Match offline float64 unprojection, then float32 world/footprint."""
    h,w=depth.shape
    yy,xx=torch.meshgrid(torch.arange(h,device=depth.device,dtype=torch.float64)+.5,
                         torch.arange(w,device=depth.device,dtype=torch.float64)+.5,indexing="ij")
    ip=matrix(camera,"inverse_projection",depth.device)
    iv=matrix(camera,"inverse_view",depth.device)
    def unproject(x,y):
        clip=torch.stack((x/w*2-1,1-y/h*2,depth.double(),torch.ones_like(x))).flatten(1)
        view=ip@clip
        view=view/torch.where(view[3:4].abs()>1e-12,view[3:4],1)
        world=iv@view
        world=world/torch.where(world[3:4].abs()>1e-12,world[3:4],1)
        return world[:3].reshape(3,h,w)
    world=unproject(xx,yy)
    footprint=torch.maximum((unproject(xx+1,yy)-world).norm(dim=0),
                            (unproject(xx,yy+1)-world).norm(dim=0))
    valid=torch.isfinite(depth)&(depth>=0)&(depth<1)&torch.isfinite(world).all(0)
    valid &= torch.isfinite(footprint)&(footprint>1e-10)
    return world.float(),footprint.float(),valid

def confidence(aovs,cameras):
    """GPU port of preprocess.build_validated_correspondence confidence.

    Same 4-tap weights, surface keys, .95 normal threshold, .10 roughness
    epsilon, 1.5 footprint tolerance. No visibility shortcut or ground truth.
    """
    depth=aovs["depth"][:,0];flat=aovs["flat_normal"];material=aovs["material"];keys=aovs["key"]
    h,w=depth.shape[-2:]
    world,footprint,valid=zip(*(reconstruct(depth[e],cameras[name])
                              for e,name in enumerate(("left","right"))))
    outputs=[]
    for target in range(2):
        source=1-target;cam=cameras[("left","right")[source]]
        wh=torch.cat((world[target].double(),torch.ones_like(depth[target][None],dtype=torch.float64)))
        clip=(matrix(cam,"projection",depth.device)@matrix(cam,"view",depth.device))@wh.flatten(1)
        den=clip[3];ndc=clip[:3]/torch.where(den.abs()>1e-12,den,1)
        projvalid=(torch.isfinite(clip).all(0)&(den>0)&(ndc[:2].abs()<=1).all(0)&
                   (ndc[2]>=0)&(ndc[2]<=1)&torch.isfinite(wh).all(0).flatten()).reshape(h,w)
        px=((ndc[0]*.5+.5)*w).reshape(h,w)
        py=((1-(ndc[1]*.5+.5))*h).reshape(h,w)
        bx=torch.floor(torch.nan_to_num(px,nan=-1e9,posinf=1e9,neginf=-1e9)-.5).long()
        by=torch.floor(torch.nan_to_num(py,nan=-1e9,posinf=1e9,neginf=-1e9)-.5).long()
        fx=px-(bx+.5);fy=py-(by+.5)
        weights=[(1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy]
        tn=flat[target];tnlen=tn.norm(dim=0);tn=tn/tnlen.clamp_min(1e-12)
        tolerance=(1.5*footprint[target]).clamp_min(1e-8)
        out=torch.zeros_like(depth[target])
        for weight,(dx,dy) in zip(weights,((0,0),(1,0),(0,1),(1,1))):
            ix=bx+dx;iy=by+dy
            inside=(ix>=0)&(ix<w)&(iy>=0)&(iy<h)
            sx=ix.clamp(0,w-1);sy=iy.clamp(0,h-1)
            sn=flat[source,:,sy,sx];snlen=sn.norm(dim=0);sn=sn/snlen.clamp_min(1e-12)
            dot=(tn*sn).sum(0)
            rough=(material[source,1,sy,sx]-material[target,1]).abs()
            delta=(world[source][:,sy,sx]-world[target]).norm(dim=0)
            good=valid[target]&projvalid&inside&valid[source][sy,sx]
            good &= (keys[source,:,sy,sx]==keys[target]).all(0)
            good &= (tnlen>1e-8)&(snlen>1e-8)&(dot>=.95)&(rough<=.10)&(delta<=tolerance)
            quality=((dot-.95)/.05).clamp(0,1)*(1-rough/.10).clamp(0,1)*torch.exp(-delta/tolerance)
            # Offline normalized weights * quality * coverage cancel exactly.
            out += torch.nan_to_num(weight.float()).clamp(0,1)*torch.where(good,quality,0)
        outputs.append(out)
    return torch.stack(outputs)[None,:,None]

def exposure(color):
    assert color.shape[-1]%16==0 and color.shape[-2]%16==0
    lum=color[:,0]*.212671+color[:,1]*.715160+color[:,2]*.072169
    bins=F.avg_pool2d(lum[:,None],16,16).flatten(1)
    mask=bins>1e-8
    count=mask.sum(1)
    mean=torch.where(mask,torch.log2(bins.clamp_min(1e-8)),0).sum(1)/count.clamp_min(1)
    eyes=torch.where(count>0,.18/torch.exp2(mean),1)
    return torch.exp(torch.log(eyes).mean())

def unpack(buffer,h,w):
    eyes=buffer.reshape(2,20*h*w)
    specs={"color":(0,3),"albedo":(3,3),"normal":(6,3),"flat_normal":(9,3),
           "depth":(12,1),"material":(13,4),"key":(17,2)}
    out={}
    for name,(offset,channels) in specs.items():
        v=eyes[:,offset*h*w:(offset+channels)*h*w].reshape(2,h,w,channels).permute(0,3,1,2)
        out[name]=v.view(torch.int32) if name=="key" else v
    return out

def receive(file):
    line=file.readline()
    return json.loads(line) if line else None
def send(sock,value):
    sock.sendall((json.dumps(value,allow_nan=False)+"\n").encode())

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--socket",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--model",choices=("identity","h4-h2","h4-h4"),required=True)
    parser.add_argument("--wide",action="store_true")
    parser.add_argument("--verify",action="store_true",help="Offline equivalence checks on first frame, not timed performance")
    args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    assert not Path(args.socket).exists(),"Never overwrite another worker socket"
    assert (TRAIN/"PAUSED").exists()
    torch.set_num_threads(4);torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    net=None
    if args.model!="identity":
        meta=c.read("/data2/syq/stereo-oidn-scf-20261008/results/scf-on/milestones/epoch-2000.json")
        cp=Path(meta["checkpoint"]);assert c.sha(cp)==meta["checkpoint_sha256"]
        saved=torch.load(cp,map_location="cpu",weights_only=True)
        state={k.removeprefix("network."):v for k,v in saved["model_state"].items()}
        net=(StereoCenterFusionOIDN if args.model=="h4-h2" else H4ReturnStereoCenterFusionOIDN)()
        net.load_state_dict(state,strict=True);net=net.cuda().half().eval()
    server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
    server.bind(args.socket);server.listen(1);os.chmod(args.socket,0o600)
    print("READY",args.socket,flush=True)
    conn,_=server.accept();conn.settimeout(600)
    log=(out/"worker.jsonl").open("x")
    try:
        data,anc,flags,_=conn.recvmsg(1,socket.CMSG_SPACE(4))
        assert data==b"F" and not flags
        fds=array.array("i")
        for level,kind,value in anc:
            if level==socket.SOL_SOCKET and kind==socket.SCM_RIGHTS:fds.frombytes(value[:4])
        assert len(fds)==1
        file=conn.makefile("rb")
        meta=receive(file);h,w=meta["height"],meta["width"]
        assert meta["layout"]=="capture-20words-v1" and meta["dedicated"]
        uuid=str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-").replace("-","")
        assert bytes(meta["uuid"]).hex()==uuid,(meta["uuid"],uuid)
        external=ExternalArray(fds[0],meta)
        buffer=torch.as_tensor(external,device="cuda")
        assert buffer.data_ptr()==external.pointer.value
        aovs=unpack(buffer,h,w)
        c.write(out/"worker-meta.json",dict(args=vars(args),vulkan=meta,cuda_uuid=uuid,
            python=sys.executable,torch=torch.__version__,source=c.record(__file__),
            checkpoint=c.record(cp) if net else None,precision="FP16 network, FP32 geometry, FP64 unprojection reference parity",
            exposure="current noisy, official estimator per eye + geometric mean",visibility="online four-tap validated correspondence",
            interop="Vulkan OPAQUE_FD -> CUDA external memory; no image host transfer; host-synchronized",
            model_sources={str(p):c.sha(p) for p in (TRAIN/"code/stereo_oidn/scf_model.py",
                TRAIN/"code/stereo_oidn/scf_h4_model.py",TRAIN/"code/stereo_oidn/scf_geometry.py")}))
        send(conn,{"ok":True})
        frame=0
        while (request:=receive(file)) is not None:
            start=time.perf_counter()
            events=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
            events[0].record()
            if net:
                if frame==0:
                    print("AOV_FINITE", {k:int((~torch.isfinite(v)).sum()) for k,v in aovs.items() if k!="key"},flush=True)
                # Fresh geometry/visibility from this exact frame, never an NPZ.
                vis=confidence(aovs,request["cameras"])
                geo=geometry_from_ndc_capture(aovs["depth"][None],request["cameras"],
                    visibility=vis,canvas_padding=(0,512 if args.wide else 0))
                # Match _synchronous_model_arrays in the dataset preprocessor:
                # raster AOVs may be undefined on background pixels.
                noisy=torch.nan_to_num(aovs["color"],nan=0.,posinf=0.).clamp_min(0)
                exp=exposure(noisy)
                packed=torch.cat((c.base.PUTransferFunction().forward(noisy*exp),
                    torch.nan_to_num(aovs["albedo"],nan=0.).clamp(0,1),
                    torch.nan_to_num(aovs["normal"],nan=0.).clamp(-1,1)*.5+.5),1).contiguous()[None].half()
                if frame==0:
                    assert packed.flatten(0,1).is_contiguous()
                    c.write(out/"input-layout.json",dict(nchw_contiguous=True,
                        input_shape=list(packed.shape),input_strides=list(packed.stride()),
                        model_weight_strides=list(next(net.parameters()).stride())))
                events[1].record()
                with torch.autocast("cuda",dtype=torch.float16):pu=net(packed,geo)
                events[2].record()
                result=c.base.PUTransferFunction().inverse(pu[0].float().clamp_min(0))/exp
                if not torch.isfinite(result).all():
                    print("NONFINITE",dict(exposure=float(exp),packed_nan=int((~torch.isfinite(packed)).sum()),
                        pu_nan=int((~torch.isfinite(pu)).sum()),pu_max=float(pu.nan_to_num().max()),
                        result_nan=int((~torch.isfinite(result)).sum())),flush=True)
                    raise RuntimeError("Non-finite HDR prediction")
                if args.verify and frame==0:
                    verify(aovs,request["cameras"],vis,exp,geo,packed,result,net,out,args.wide)
                aovs["color"].copy_(result)
            else:
                events[1].record();events[2].record()
                if args.verify and frame==0:
                    c.write(out/"identity.json",dict(finite=bool(torch.isfinite(aovs["color"]).all()),
                        mean=float(aovs["color"].mean()),max=float(aovs["color"].max())))
                    np.save(out/"expected-frame0.npy",aovs["color"].cpu().numpy())
            events[3].record();events[3].synchronize()
            record=dict(frame=frame,worker_wall_ms=(time.perf_counter()-start)*1000,
                prepare_gpu_ms=events[0].elapsed_time(events[1]),
                network_gpu_ms=events[1].elapsed_time(events[2]),
                inverse_write_gpu_ms=events[2].elapsed_time(events[3]),
                total_gpu_timeline_ms=events[0].elapsed_time(events[3]))
            log.write(json.dumps(record)+"\n");log.flush()
            send(conn,{"ok":True,"frame":request["frame"]})
            frame+=1
        c.write(out/"worker-complete.json",{"frames":frame,"success":True})
    except Exception:
        traceback.print_exc()
        try:send(conn,{"ok":False,"error":traceback.format_exc()})
        except Exception:pass
        raise
    finally:
        conn.close();server.close();log.close()
        Path(args.socket).unlink(missing_ok=True)

def verify(aovs,cameras,vis,exp,geo,packed,result,net,out,wide):
    from stereo_oidn.preprocess import build_validated_correspondence,camera_from_stage
    cpu={k:v.cpu().numpy().copy() for k,v in aovs.items()}
    reference=[]
    for target in range(2):
        source=1-target
        def params(prefix,i):
            return {prefix+"_depth":cpu["depth"][i],prefix+"_flat_normal":cpu["flat_normal"][i],
                prefix+"_material":cpu["material"][i],prefix+"_key":cpu["key"][i],
                prefix+"_camera":camera_from_stage(cameras[("left","right")[i]])}
        ref=build_validated_correspondence(**params("target",target),**params("source",source))
        reference.append(ref["confidence"])
    reference=np.stack(reference)[None]
    diff=np.abs(reference-vis.cpu().numpy())
    assert diff.mean()<1e-5 and np.quantile(diff,.999)<1e-3,(diff.mean(),diff.max())
    refexp,eyes=c.base.pair_exposure(np.maximum(cpu["color"],0))
    assert abs(float(exp)/refexp-1)<1e-5,(float(exp),refexp)
    refgeo=geometry_from_ndc_capture(aovs["depth"].cpu()[None],cameras,
        visibility=torch.from_numpy(reference),canvas_padding=(0,512 if wide else 0)).to("cuda")
    errors={}
    for level in (2,4):
        errors[str(level)]={key:float((getattr(geo.levels[level],key)-
                getattr(refgeo.levels[level],key)).abs().max())
            for key in ("grid","valid","center_depth","visibility")}
        assert errors[str(level)]["valid"]<.001,errors
        assert errors[str(level)]["grid"]<.002,errors
    with torch.autocast("cuda",dtype=torch.float16):refpu=net(packed,refgeo)
    refout=c.base.PUTransferFunction().inverse(refpu[0].float().clamp_min(0))/refexp
    d=result-refout
    checks=dict(confidence_mean_abs=float(diff.mean()),confidence_max_abs=float(diff.max()),
        confidence_p999=float(np.quantile(diff,.999)),exposure=float(exp),reference_exposure=refexp,
        geometry=errors,hdr_rmse=float(d.square().mean().sqrt()),
        hdr_relative_rmse=float(d.square().mean().sqrt()/refout.square().mean().sqrt().clamp_min(1e-8)))
    assert checks["hdr_relative_rmse"]<.005,checks
    c.write(out/"verification.json",checks)
    np.save(out/"expected-frame0.npy",result.cpu().numpy())

if __name__=="__main__":main()

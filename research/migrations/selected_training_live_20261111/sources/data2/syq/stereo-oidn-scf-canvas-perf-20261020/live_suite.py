"""Matched integrated latency suite: 3 scenes, 4 model/canvas cases + renderer."""
import json,os,subprocess,sys,time,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
REPO=Path("/data2/syq/code/tauray-stereo-oidn-rig-replay-data")
PY="/data3/syq/mono-oidn-official-20260918/env/bin/python"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main():
    assert read(P/"live/h2-full-preflight/complete.json")["complete"]
    assert (P/"live/h2-full-preflight/verification.json").exists()
    for name in ("identity-preflight","h2-small-preflight-v2","h4-small-preflight"):
        assert read(P/"live"/name/"renderer-output-parity.json")["exact_equal"]
    assert not (P/"live-suite-complete.json").exists()
    files=[p for root in ("src","shader") for p in (REPO/root).rglob("*") if p.is_file()]
    files += [REPO/"CMakeLists.txt",P/"live-build/tauray",P/"live_worker.py",P/"live_run.py",Path(__file__)]
    provenance=dict(created_unix=time.time(),git_head=subprocess.check_output(
        ["git","rev-parse","HEAD"],cwd=REPO,text=True).strip(),
        files={str(p):sha(p) for p in files},warmup=10,measured=30,frames=40,
        scope="renderer.render entry through completed final GPU image; headless no file readback; no display scanout",
        pipeline="current frame render -> Vulkan pack -> CUDA external memory -> current-frame correspondence + SCF geometry + exposure -> FP16 SCF -> inverse PU -> Vulkan rgba16f writeback -> linear tonemap -> GPU completion",
        note="CPU-synchronized proof-of-integration, not optimized production. No cached images/geometry. GPU0 only, GPU1 idle.",
        cpu_sync="host timeline wait + Unix socket metadata/ack + CUDA stream synchronization",
        precision="NCHW FP16 network; FP32 routing; FP64 unprojection to match offline geometry",
        checkpoint="same original SCF-on epoch2000 weights for controlled architecture/canvas timing, not H4 quality assessment")
    (P/"live-protocol.json").write_text(json.dumps(provenance,indent=2)+"\n")
    with (P/"integration.patch").open("w") as f:
        subprocess.run(["git","diff","--","CMakeLists.txt","src"],cwd=REPO,stdout=f,check=True)
    tasks=[]
    orders=[
        ("none","h4-h2-narrow","h4-h4-wide","h4-h2-wide","h4-h4-narrow"),
        ("none","h4-h4-narrow","h4-h2-wide","h4-h4-wide","h4-h2-narrow"),
        ("none","h4-h2-wide","h4-h4-narrow","h4-h2-narrow","h4-h4-wide")]
    for scene,order in zip(("bathroom","modern-hall","living-room"),orders):
        for case in order:
            name="perf-"+scene+"-"+case
            command=[PY,str(P/"live_run.py"),"--name",name,"--scene",scene,"--frames","40",
                     "--model","none" if case=="none" else case.rsplit("-",1)[0]]
            if case.endswith("wide"):command.append("--wide")
            tasks.append(dict(name=name,scene=scene,case=case,command=command))
    (P/"live-tasks.json").write_text(json.dumps(tasks,indent=2)+"\n")
    for task in tasks:
        result=subprocess.run(task["command"],check=True)
    (P/"live-suite-complete.json").write_text(json.dumps(dict(complete=True,tasks=len(tasks),
        unix=time.time()))+"\n")
    print("ALL LIVE TESTS COMPLETE",flush=True)
if __name__=="__main__":main()

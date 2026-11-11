"""Retain native-layout first pass; repeat model cases with explicit NCHW."""
from pathlib import Path
import json,hashlib,subprocess,time
P=Path(__file__).resolve().parent
read=lambda p:json.loads(Path(p).read_text())
assert read(P/"live-suite-complete.json")["complete"]
assert not (P/"live-nchw-complete.json").exists()
protocol=read(P/"live-protocol.json")
protocol["first_pass_protocol"]="live-protocol.json"
protocol["files"]={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in protocol["files"]}
protocol["created_unix"]=time.time()
protocol["layout"]="explicit contiguous NCHW input and NCHW weights, same as standalone reference"
protocol["first_pass_note"]="First pass inherited channels-last input from Vulkan HWC planes; retained untouched. All 12 model cases repeated after an explicit contiguous packing conversion. The 3 renderer-only baselines have no tensor layout and are reused."
tasks=read(P/"live-tasks.json")
for task in tasks:
    if task["case"]!="none":
        old=task["name"];task["name"]=old.replace("perf-","perf-nchw-",1)
        task["command"]=[task["name"] if s==old else s for s in task["command"]]
        if task["scene"]=="bathroom" and task["case"] in ("h4-h2-narrow","h4-h4-wide"):
            task["command"].append("--verify")
(P/"live-nchw-protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
(P/"live-nchw-tasks.json").write_text(json.dumps(tasks,indent=2)+"\n")
for task in tasks:
    if task["case"]=="none":continue
    subprocess.run(task["command"],check=True)
    assert read(P/"live"/task["name"]/"input-layout.json")["nchw_contiguous"]
(P/"live-nchw-complete.json").write_text(json.dumps(dict(complete=True,tasks=15,repeated_models=12,unix=time.time()))+"\n")
print("ALL NCHW LIVE TESTS COMPLETE",flush=True)

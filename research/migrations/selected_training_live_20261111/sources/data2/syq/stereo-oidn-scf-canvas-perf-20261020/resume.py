"""Verify the benchmark and exact saved state before resuming the original queue."""
from pathlib import Path
import json,hashlib,subprocess,time,sys
import torch
P=Path(__file__).resolve().parent
RUN=Path("/data2/syq/stereo-oidn-scf-h4-20261020")
PY="/data3/syq/mono-oidn-official-20260918/env/bin/python"
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sys.executable==PY
assert read(P/"results/summary.json")["complete"]
assert read(P/"live-suite-complete.json")["complete"]
assert read(P/"live-nchw-complete.json")["complete"]
assert read(P/"live-results.json")["complete"]
assert not (RUN/"PAUSED").exists() and not (RUN/"PAUSE_AFTER_EPOCH").exists()
pause=read(RUN/"on/results/scf-h4-on/paused.json")
assert pause["epoch"]==572
assert sha(pause["checkpoint"]["path"])==pause["checkpoint"]["sha256"]
full=torch.load(pause["checkpoint"]["path"],map_location="cpu",weights_only=True)
assert full["epoch"]==572 and all(k in full for k in ("optimizer","scheduler","scaler","ranks"))
assert len(full["ranks"])==2 and full["amp_skips"]==0
assert sha(full["checkpoint"]["path"])==full["checkpoint"]["sha256"]
assert full["config"]==read(RUN/"on/config/scf-h4-on.json")
for p,h in read(RUN/"on/audits/approved.json")["files"].items():assert sha(p)==h,p
sys.path.insert(0,str(RUN))
import runner
assert runner.free()
session="scf-h4-on-20261020"
assert subprocess.run(["tmux","has-session","-t",session],capture_output=True).returncode!=0
command=["tmux","new-session","-d","-s",session,"-c",str(RUN),
         f"env PYTHONDONTWRITEBYTECODE=1 NUMPY_MADVISE_HUGEPAGE=0 {PY} {RUN}/runner.py >> {RUN}/logs/runner.log 2>&1"]
record=dict(epoch=572,checkpoint=pause["checkpoint"],optimizer_state_present=True,
            model_sha256=full["model_sha256"],command=command,unix=time.time())
(P/"resume.json").write_text(json.dumps(record,indent=2)+"\n")
subprocess.run(command,check=True)
print(json.dumps(record,indent=2))

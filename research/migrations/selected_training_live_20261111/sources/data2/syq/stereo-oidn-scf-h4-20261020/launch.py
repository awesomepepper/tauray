"""Launch the approved queue in tmux and preserve the exact command."""
import json, os, subprocess, sys, time, hashlib
from pathlib import Path
P = Path(__file__).resolve().parent
PY = "/data3/syq/mono-oidn-official-20260918/env/bin/python"
def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sys.executable == PY
assert read(P/"audits/preflight.json")["complete"]
assert not (P/"PAUSED").exists() and not (P/"PAUSE_AFTER_EPOCH").exists()
assert not (P/"on/results/scf-h4-on").exists(), "Inspect any existing formal artifacts before launch"
for p,h in read(P/"on/audits/approved.json")["files"].items():
    assert sha(p) == h, p
import runner
assert runner.free(), "Both approved GPUs must be available before launching"
session = "scf-h4-on-20261020"
assert subprocess.run(["tmux","has-session","-t",session],capture_output=True).returncode != 0
shell_command = (
    f"env PYTHONDONTWRITEBYTECODE=1 NUMPY_MADVISE_HUGEPAGE=0 "
    f"{PY} {P}/runner.py >> {P}/logs/runner.log 2>&1"
)
cmd = ["tmux","new-session","-d","-s",session,"-c",str(P),shell_command]
record = dict(unix=time.time(),python=PY,session=session,command=cmd,
              train_command=[PY,"-m","torch.distributed.run","--standalone","--nproc-per-node=2",str(P/"on/train.py")],
              test_command=[PY,"-m","torch.distributed.run","--standalone","--nproc-per-node=2",str(P/"on/evaluate.py")],
              gpu_uuids=runner.GPUS,environment=runner.env("on"),
              preflight_sha256=sha(P/"audits/preflight.json"))
# Preserve only task-specific environment, never unrelated credential variables.
record["environment"] = {k:v for k,v in record["environment"].items()
    if k in ("CUDA_VISIBLE_DEVICES","NUMPY_MADVISE_HUGEPAGE","PYTHONDONTWRITEBYTECODE",
             "OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","TMPDIR",
             "XDG_CACHE_HOME","TORCHINDUCTOR_CACHE_DIR","TORCHINDUCTOR_COMPILE_THREADS")}
(P/"audits/launch.json").write_text(json.dumps(record,indent=2)+"\n")
subprocess.run(cmd,check=True)
print(json.dumps({k:v for k,v in record.items() if k!="environment"},indent=2))

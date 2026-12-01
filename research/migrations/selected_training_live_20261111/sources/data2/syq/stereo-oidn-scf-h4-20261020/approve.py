"""Freeze sources after actual official-init, DDP recovery and evaluation checks."""
import ast, hashlib, json, time, subprocess
from pathlib import Path
import xml.etree.ElementTree as ET
import torch
P = Path(__file__).resolve().parent
OLD = Path("/data2/syq/stereo-oidn-scf-wide-20261018")
BASE = Path("/data2/syq/stereo-oidn-official-six-20260919")
REPO = Path("/data2/syq/code/tauray-stereo-oidn-rig-replay-data")
OUT = P / "on"
def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d): Path(p).write_text(json.dumps(d,indent=2)+"\n")

assert not (P/"PAUSED").exists()
tests = read(P/"audits/model-tests.json")
assert tests["complete"] and tests["skipped"] == 0
suite = ET.parse(P/"audits/repo-tests.xml").getroot()
cases = suite.findall(".//testcase")
assert cases and not suite.findall(".//failure") and not suite.findall(".//error") and not suite.findall(".//skipped")
for p,h in read(P/"audits/bootstrap.json")["parent_files"].items():
    assert sha(p) == h, ("baseline source changed",p)
assert sha(P/"code/stereo_oidn/scf_h4_model.py") == sha(REPO/"research/stereo_oidn/stereo_oidn/scf_h4_model.py")
assert read(OUT/"audits/data-check.json")["complete"]
assert read(OUT/"audits/eval-smoke-epoch3.json")["complete"]
result = OUT/"smoke/scf-h4-on"
st = read(result/"status.json")
assert st["stage"] == "complete" and st["epoch"] == 3 and st["amp_skips"] == 0
assert st["checkpoint_writer_rank"] == 0 and len(st["ranks"]) == 2
assert len({r["model_sha256"] for r in st["ranks"]}) == 1
resume = list((result/"attempts").glob("*/resume.json"))
assert len(resume) == 1
r = read(resume[0])
assert r["epoch"] == 2 and r["optimizer_scheduler_scaler_exact"] and r["ranks_rng_restored"] == 2
for f in (result/"attempts").glob("*/initialization-rank*.json"):
    r = read(f)
    assert r["imported_code"] == str(P/"code/stereo_oidn/scf_h4_model.py")
    assert r["official"]["application"]["matched_tensor_count"] == 32 and r["all_trainable"]
cfg = read(OUT/"config/scf-h4-on.json")
oldcfg = read(OLD/"on/config/scf-wide-on.json")
assert {k:v for k,v in cfg.items() if k not in ("name","model_id","output","source")} == {
    k:v for k,v in oldcfg.items() if k not in ("name","model_id","output","source")}
assert cfg["resume_training_checkpoint"] is None and not Path(cfg["output"]).exists()
pause = Path("/data2/syq/stereo-oidn-fwc-pt-20261017")
assert (pause/"PAUSED").exists() and read(pause/"queue-status.json")["stage"] == "paused_after_epoch"
full = torch.load(pause/"results/fwc-pt/latest.training.pth",map_location="cpu",weights_only=True)
assert full["epoch"] == 386 and all(k in full for k in ("optimizer","scheduler","scaler","ranks"))
files = list((P/"code").rglob("*.py")) + list(P.glob("*.py")) + list((P/"tests").glob("*.py")) + list(OUT.glob("*.py"))
for f in files: ast.parse(f.read_text(),str(f))
files += [P/"PROTOCOL.txt",P/"canvas.json",OUT/"config/scf-h4-on.json",OUT/"geometry-index.json",
          P/"audits/model-tests.json",P/"audits/repo-tests.xml",OUT/"audits/data-check.json",
          BASE/"core.py",BASE/"config/train-on.json",
          Path("/data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza")]
for rel,h in read(BASE/"plan.json")["upstream"].items():
    assert sha(BASE/rel) == h
    files.append(BASE/rel)
for p,h in read(OUT/"audits/data-check.json")["cache_files"].items():
    # Already hashed in check_data; record manifests and its verified receipt.
    assert Path(p).is_file()
visited = set()
for v in read(OUT/"geometry-index.json")["samples"].values():
    ready = Path(v["ready"]["path"])
    if ready in visited: continue
    visited.add(ready)
    assert sha(ready) == v["ready"]["sha256"]
    files.append(ready)
    for f,h in read(ready)["files"].items():
        assert sha(ready.parent/f) == h, ("geometry changed",ready,f)
# Pin evaluation manifests and matched reference summaries, including WideCanvas.
import sys
sys.path.insert(0,str(OUT))
from common import cohort
for layer in ("kitchen","oldnoise","newnoise","newpose"):
    mf, prior = cohort(layer)
    files += [mf,prior/"summary.json",
              OLD/"on/evaluation/epoch-2000"/layer/"summary.json",
              Path("/data2/syq/stereo-oidn-scf-20261008/evaluation/epoch-2000")/layer/"summary.json",
              Path("/data2/syq/stereo-oidn-warp-concat-20261010/evaluation")/layer/"on/summary.json"]
    expected = {s["id"] for s in read(mf)["samples"]}
    for f in files[-3:]:
        d = read(f)
        assert d["complete"] and set(d["samples"]) == expected
files.append(BASE/"evaluation-20260923/evaluate.py")
write(OUT/"audits/approved.json",dict(
    complete=True,files={str(f):sha(f) for f in files},fresh_official_init=True,
    epochs=2000,world_size=2,global_pair_batch=8,full_state_resume_test=True,
    parent_configuration_unchanged_except_identity_paths=True,unix=time.time()))
patch = subprocess.check_output(["git","-C",str(REPO),"diff","--binary"],text=True)
for rel in ("research/stereo_oidn/stereo_oidn/scf_h4_model.py",
            "research/stereo_oidn/tests/test_scf_h4_oidn.py",
            "research/stereo_oidn/docs/scf_h4_return.md"):
    d = subprocess.run(["git","diff","--no-index","--","/dev/null",str(REPO/rel)],capture_output=True,text=True)
    assert d.returncode in (0,1)
    patch += d.stdout
(P/"audits/repository.patch").write_text(patch)
write(P/"audits/preflight.json",dict(
    complete=True,repo_test_count=len(cases),skipped=0,paused_fwc_epoch=386,
    git_head=subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],text=True).strip(),
    repository_patch_sha256=sha(P/"audits/repository.patch"),
    experiment_source_sha256={str(f):sha(f) for f in files if f.suffix==".py"},
    unix=time.time()))
print("APPROVED",len(files),"files;",len(cases),"repository tests")

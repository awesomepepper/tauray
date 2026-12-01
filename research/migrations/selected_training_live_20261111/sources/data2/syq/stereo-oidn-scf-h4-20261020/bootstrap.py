"""Mechanical isolated copy of the completed WideCanvas-on experiment."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess

P = Path(__file__).resolve().parent
OLD = Path("/data2/syq/stereo-oidn-scf-wide-20261018")
REPO = Path("/data2/syq/code/tauray-stereo-oidn-rig-replay-data")
PKG = REPO / "research/stereo_oidn/stereo_oidn"
assert not (P / "code").exists()
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
for name in ("audits", "logs", "tests", "on/config", "on/logs", "on/jobs",
             "on/tmp", "on/cache", "on/audits"):
    (P / name).mkdir(parents=True, exist_ok=True)
parents = list((OLD / "code").rglob("*.py")) + list((OLD / "on").glob("*.py"))
proof = {str(p): sha(p) for p in parents}
shutil.copytree(OLD / "code", P / "code", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
shutil.copy2(PKG / "scf_h4_model.py", P / "code/stereo_oidn/scf_h4_model.py")
# Only register the new architecture; preserve the baseline for same-weight tests.
p = P / "code/stereo_oidn/__init__.py"
s = p.read_text().replace(
    'EXPERIMENTAL_MODEL_IDS = ("centered-trunk-h4-h2-scf-wide-splat",)',
    'EXPERIMENTAL_MODEL_IDS = ("centered-trunk-h4-h2-scf-wide-splat", "centered-trunk-h4-h4-scf-splat")'
).replace('    if model_id in {\n        "centered-trunk-h4-splat",',
          '    if model_id in {\n        "centered-trunk-h4-h4-scf-splat",\n        "centered-trunk-h4-splat",')
assert '"centered-trunk-h4-h4-scf-splat"' in s
p.write_text(s)
p = P / "code/stereo_oidn/oidn_weights.py"
s = p.read_text().replace(
    '        if model_id == "centered-trunk-h4-h2-scf-wide-splat":',
    '        if model_id == "centered-trunk-h4-h4-scf-splat":\n'
    '            target_class = "H4ReturnStereoCenterFusionOIDN"\n'
    '            state_key = "centered_trunk_h4_h2_scf"\n'
    '        elif model_id == "centered-trunk-h4-h2-scf-wide-splat":')
p.write_text(s)
for name in ("common.py", "train.py", "evaluate.py", "check_data.py"):
    s = (OLD / "on" / name).read_text().replace("scf-wide-on", "scf-h4-on")
    if name == "common.py":
        s = s.replace("from stereo_oidn.scf_model import StereoCenterFusionOIDN,MODEL_ID",
                      "from stereo_oidn.scf_h4_model import H4ReturnStereoCenterFusionOIDN as StereoCenterFusionOIDN,MODEL_ID")
    if name == "train.py":
        s = s.replace("sys.modules['stereo_oidn.scf_model']", "sys.modules['stereo_oidn.scf_h4_model']")
    if name == "evaluate.py":
        s = s.replace("SCF-WideCanvas", "SCF-H4→H4 (WideCanvas)")
        s = s.replace("        merged.update(wc['results'])",
            "        merged.update(wc['results'])\n"
            "        wide=read(Path('/data2/syq/stereo-oidn-scf-wide-20261018/on/evaluation/epoch-2000')/layer/'summary.json')\n"
            "        assert wide['complete'] and set(wide['samples'])==set(new['samples'])\n"
            "        merged.update(wide['results'])")
        s = s.replace("('scf-h4-on','SCF-H4→H4 (WideCanvas)')",
                      "('scf-wide-on','SCF-WideCanvas H4→H2'),('scf-h4-on','SCF-H4→H4 (WideCanvas)')")
    (P / "on" / name).write_text(s)
for name in ("canvas.json",):
    shutil.copy2(OLD / name, P / name)
shutil.copy2(OLD / "on/geometry-index.json", P / "on/geometry-index.json")
cfg = json.loads((OLD / "on/config/scf-wide-on.json").read_text())
cfg.update(name="scf-h4-on", model_id="centered-trunk-h4-h4-scf-splat",
           output=str(P / "on/results/scf-h4-on"),
           source=str(P / "code/stereo_oidn/scf_h4_model.py"))
(P / "on/config/scf-h4-on.json").write_text(json.dumps(cfg, indent=2) + "\n")
s = (OLD / "runner.py").read_text().replace("scf-wide-", "scf-h4-")
s = s.replace("for mode in ('on','off'):", "for mode in ('on',):")
s = s.replace("for m in ('on','off')", "for m in ('on',)")
s = s.replace("fresh WideCanvas on -> test -> off -> test", "fresh SCF-H4 on -> test")
(P / "runner.py").write_text(s)
record = dict(parent=str(OLD), parent_files=proof,
              git_head=subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
              git_status=subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain"], text=True),
              new_model_source=sha(PKG / "scf_h4_model.py"),
              shared_geometry_cache="/data1/syq/stereo-oidn-scf-wide-20261018/on/geometry")
(P / "audits/bootstrap.json").write_text(json.dumps(record, indent=2) + "\n")
print("ISOLATED_COPY_READY", P)

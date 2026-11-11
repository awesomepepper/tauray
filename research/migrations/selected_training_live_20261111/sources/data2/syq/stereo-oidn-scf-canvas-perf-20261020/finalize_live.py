from pathlib import Path
import json,hashlib,subprocess,time,sys
P=Path(__file__).resolve().parent
REPO=Path("/data2/syq/code/tauray-stereo-oidn-rig-replay-data")
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())
assert read(P/"live-results.json")["complete"]
with (P/"integration.patch").open("w") as f:
    subprocess.run(["git","diff","--","CMakeLists.txt","src"],cwd=REPO,stdout=f,check=True)
    for path in ("src/scf_live_stage.hh","src/scf_live_stage.cc","shader/scf_live_unpack.comp"):
        r=subprocess.run(["git","diff","--no-index","--","/dev/null",path],cwd=REPO,stdout=f)
        assert r.returncode==1
approved=read("/data2/syq/stereo-oidn-scf-h4-20261020/on/audits/approved.json")
assert all(sha(p)==h for p,h in approved["files"].items())
telemetry=[json.loads(x) for name in ("live-telemetry.jsonl","live-nchw-telemetry.jsonl")
           for x in (P/name).read_text().splitlines()]
assert all("GPU-8042e5e1-c09e-fb70-fa5f-60b7905fb625" not in x["processes"] for x in telemetry)
assert all(len(x["processes"].splitlines())<=2 for x in telemetry)
result=dict(unix=time.time(),integration_patch_sha256=sha(P/"integration.patch"),
    python=sys.executable,python_version=sys.version,
    gpu_driver_info=subprocess.check_output(["nvidia-smi",
        "--query-gpu=uuid,name,driver_version","--format=csv,noheader"],text=True),
    renderer_sha256=sha(P/"live-build/tauray"),training_source_hashes_unchanged=len(approved["files"]),
    telemetry_samples=len(telemetry),gpu1_idle=True,gpu0_max_compute_processes=2,
    checks={name:read(P/"live"/name/"renderer-output-parity.json") for name in
            ("identity-preflight","h2-small-preflight-v2","h4-small-preflight")},
    full_resolution_check=read(P/"live/h2-full-preflight/verification.json"),
    final_nchw_checks={name:read(P/"live"/name/"verification.json") for name in
        ("perf-nchw-bathroom-h4-h2-narrow","perf-nchw-bathroom-h4-h4-wide")},
    artifacts={name:sha(P/name) for name in ("live-results.json","results/summary.json",
        "LIVE-RESULTS.txt","RESULTS.txt","live_worker.py","live_run.py","live_report.py")})
(P/"final-audit.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))

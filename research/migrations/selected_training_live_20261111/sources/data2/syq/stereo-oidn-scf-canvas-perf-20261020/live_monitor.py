import json,subprocess,time
from pathlib import Path
P=Path(__file__).resolve().parent
with (P/"live-nchw-telemetry.jsonl").open("x") as f:
    for _ in range(360):
        def query(args):
            return subprocess.check_output(["nvidia-smi",*args,"--format=csv,noheader"],text=True)
        record=dict(unix=time.time(),gpus=query(["--query-gpu=uuid,pstate,utilization.gpu,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu"]),
            processes=query(["--query-compute-apps=pid,process_name,gpu_uuid,used_memory"]),
            progress=(P/"logs/live-nchw.log").read_text().splitlines()[-2:])
        f.write(json.dumps(record)+"\n");f.flush()
        if (P/"live-nchw-complete.json").exists():break
        time.sleep(5)

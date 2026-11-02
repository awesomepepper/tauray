import json,hashlib,subprocess,argparse
from pathlib import Path
P=Path(__file__).resolve().parent;R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data')
D=R/'research/stereo_oidn/stereo_oidn/native_inference';(P/'build').mkdir(exist_ok=True)
ap=argparse.ArgumentParser();ap.add_argument('--only',nargs='+',default=['frontend','visibility_h8']);args=ap.parse_args()
for name in args.only:
 src=D/f'{name}.cu';out=P/'build'/f'lib{name}.so';assert not out.exists()
 cmd=['/usr/local/cuda-12.8/bin/nvcc','-O3','--shared','-std=c++17','-Xcompiler=-fPIC','--fmad=false','-gencode=arch=compute_86,code=sm_86',str(src),'-o',str(out)]
 subprocess.run(cmd,check=True)
 out.with_suffix('.so.json').write_text(json.dumps(dict(command=cmd,source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),library_sha256=hashlib.sha256(out.read_bytes()).hexdigest()),indent=2)+'\n')

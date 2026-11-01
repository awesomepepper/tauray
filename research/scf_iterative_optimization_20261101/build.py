import hashlib,json,subprocess,argparse
from pathlib import Path
P=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--version',default='');a=ap.parse_args()
src=P/f'visibility{a.version}.cu';out=P/f'libvisibility{a.version}.so'
assert not out.exists()
cmd=['/usr/local/cuda-12.8/bin/nvcc','-O3','--shared','-std=c++17','-Xcompiler=-fPIC','--fmad=false','-gencode=arch=compute_86,code=sm_86',str(src),'-o',str(out)]
subprocess.run(cmd,check=True)
(P/f'build{a.version}.json').write_text(json.dumps(dict(command=cmd,source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(out.read_bytes()).hexdigest()),indent=2)+'\n')

import hashlib,json,subprocess
from pathlib import Path
P=Path(__file__).resolve().parent
src=P/'geometry.cu';out=P/'libgeometry.so';assert not out.exists()
cmd=['/usr/local/cuda-12.8/bin/nvcc','-O3','--shared','-std=c++17','-Xcompiler=-fPIC','--fmad=false','-gencode=arch=compute_86,code=sm_86',str(src),'-o',str(out)]
subprocess.run(cmd,check=True)
(P/'build-geometry.json').write_text(json.dumps(dict(command=cmd,source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),binary_sha256=hashlib.sha256(out.read_bytes()).hexdigest()),indent=2)+'\n')

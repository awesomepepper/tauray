"""Build an SM86/SM89 inference-only frontend without fastMath or FMA contraction."""
import argparse,subprocess,json,hashlib
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--nvcc',default='/usr/local/cuda-12.8/bin/nvcc');p.add_argument('--arch', choices=['86','89'], default='86');a=p.parse_args()
    source=Path(__file__).resolve().parents[1]/'research/stereo_oidn/stereo_oidn/native_inference/frontend.cu'
    if a.output.exists():raise FileExistsError('Choose a new output; preserve previous validated libraries')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    cmd=[a.nvcc,'-O3','--shared','-std=c++17','-Xcompiler=-fPIC','--fmad=false',f'-gencode=arch=compute_{a.arch},code=sm_{a.arch}',str(source),'-o',str(a.output)]
    subprocess.run(cmd,check=True)
    a.output.with_suffix(a.output.suffix+'.json').write_text(json.dumps(dict(cuda_arch=a.arch,command=cmd,source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),library_sha256=hashlib.sha256(a.output.read_bytes()).hexdigest()),indent=2)+'\n')
if __name__=='__main__':main()

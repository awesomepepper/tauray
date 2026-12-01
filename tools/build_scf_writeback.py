"""Build explicit SM86/SM89 fused finite-check/writeback library, no fastMath."""
import argparse,subprocess,hashlib,json
from pathlib import Path
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--nvcc',default='/usr/local/cuda-12.8/bin/nvcc');p.add_argument('--arch', choices=['86','89'], default='86');a=p.parse_args()
 if a.output.exists():raise FileExistsError(a.output)
 a.output.parent.mkdir(parents=True,exist_ok=True)
 src=Path(__file__).resolve().parents[1]/'research/stereo_oidn/stereo_oidn/native_inference/frame_writeback.cu'
 cmd=[a.nvcc,'-O3','--shared','-std=c++17','-Xcompiler=-fPIC','--fmad=false',f'-gencode=arch=compute_{a.arch},code=sm_{a.arch}',str(src),'-o',str(a.output)]
 subprocess.run(cmd,check=True)
 a.output.with_suffix('.so.json').write_text(json.dumps(dict(cuda_arch=a.arch,command=cmd,source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),library_sha256=hashlib.sha256(a.output.read_bytes()).hexdigest()),indent=2)+'\n')
if __name__=='__main__':main()

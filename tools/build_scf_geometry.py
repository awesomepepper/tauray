"""Build explicit SM86/SM89 inference-only visibility and geometry libraries."""
import argparse,subprocess,hashlib,json
from pathlib import Path
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',type=Path,required=True);ap.add_argument('--nvcc',default='/usr/local/cuda-12.8/bin/nvcc');ap.add_argument('--scales',type=int,nargs='+',choices=[1,2,4,8,16],default=[4]);ap.add_argument('--arch', choices=['86','89'], default='86');a=ap.parse_args()
    source=Path(__file__).resolve().parents[1]/'research/stereo_oidn/stereo_oidn/native_inference'
    names=['geometry']+['visibility' if s==4 else f'visibility_h{s}' for s in sorted(set(a.scales))]
    for name in names:
        if (a.output_dir/f'lib{name}.so').exists():raise FileExistsError('Choose a fresh build output; preserve validated libraries')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    for name in names:
        specialized = name in ('visibility_h1', 'visibility_h2', 'visibility_h16')
        src=source/(('visibility_h8' if specialized else name)+'.cu');out=a.output_dir/f'lib{name}.so'
        scale = name.removeprefix('visibility_h') if specialized else None
        defines=[f'-DSCF_VIS_SCALE={scale}',f'-DSCF_VIS_ENTRY=scf_confidence_h{scale}'] if specialized else []
        cmd=[a.nvcc,'-O3','--shared','-std=c++17','-Xcompiler=-fPIC','--fmad=false',f'-gencode=arch=compute_{a.arch},code=sm_{a.arch}',*defines,str(src),'-o',str(out)]
        subprocess.run(cmd,check=True)
        out.with_suffix('.so.json').write_text(json.dumps(dict(cuda_arch=a.arch,command=cmd,source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),library_sha256=hashlib.sha256(out.read_bytes()).hexdigest()),indent=2)+'\n')
if __name__=='__main__':main()

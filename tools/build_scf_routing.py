"""Build opt-in SM86/SM89 SCF routing kernels (no fastMath or FMA contraction)."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--nvcc', default='/usr/local/cuda-12.8/bin/nvcc')
    parser.add_argument('--arch', choices=['86','89'], default='86');args = parser.parse_args()
    source = Path(__file__).resolve().parents[1] / 'research/stereo_oidn/stereo_oidn/native_inference/routing.cu'
    if args.output.exists():
        raise FileExistsError('Choose a new output; do not overwrite validated libraries')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    command = [args.nvcc, '-O3', '--shared', '-std=c++17', '-Xcompiler=-fPIC', '--fmad=false',
               f'-gencode=arch=compute_{args.arch},code=sm_{args.arch}', str(source), '-o', str(args.output)]
    subprocess.run(command, check=True)
    args.output.with_suffix(args.output.suffix+'.json').write_text(json.dumps(dict(cuda_arch=args.arch,
        command=command, source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        library_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest()), indent=2)+'\n')

if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Build an explicitly selected SM86/SM89 SCF CUDA inference library outside the source tree.

Use CUTLASS d55f6beeebb6df501a250dc82827db97660f06e0, pinned by OIDN 2.5.1.
The caller supplies the dependency; this command never downloads or installs it.
"""
import argparse,hashlib,json,subprocess
from pathlib import Path

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cutlass',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--nvcc',default='nvcc')
    parser.add_argument('--arch', choices=['86','89'], default='86');args=parser.parse_args()
    include=args.cutlass.resolve()/'include'
    if not (include/'cutlass/conv/kernel/default_conv2d_fprop.h').is_file():parser.error('CUTLASS include directory is missing')
    source=Path(__file__).resolve().parents[1]/'research/stereo_oidn/stereo_oidn/native_inference/kernels.cu'
    output=args.output.resolve()
    if output.exists():parser.error('Refusing to overwrite an existing library; choose a new output path')
    output.parent.mkdir(parents=True,exist_ok=True)
    command=[args.nvcc,'-O3','-std=c++17','--shared','-Xcompiler=-fPIC','--fmad=false',f'-gencode=arch=compute_{args.arch},code=sm_{args.arch}','-I'+str(include),str(source),'-o',str(output)]
    subprocess.run(command,check=True)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    output.with_suffix(output.suffix+'.json').write_text(json.dumps(dict(cuda_arch=args.arch,command=command,source_sha256=sha(source),library_sha256=sha(output),expected_cutlass_commit='d55f6beeebb6df501a250dc82827db97660f06e0',cutlass_header_sha256=sha(include/'cutlass/conv/kernel/default_conv2d_fprop.h')),indent=2)+'\n')
    print(output)
if __name__=='__main__':main()

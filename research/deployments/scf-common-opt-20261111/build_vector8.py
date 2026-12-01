"""Build the existing FP32-accumulation kernel with an 8-half epilogue vector."""
import hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4];REPO=ROOT/'repo'
source=REPO/'research/stereo_oidn/stereo_oidn/native_inference/kernels.cu'
base=source.read_text();code=base.replace('LinearCombinationRelu<H,4,float,H','LinearCombinationRelu<H,8,float,H').replace('LinearCombination<H,4,float,H','LinearCombination<H,8,float,H')
assert code!=base and code.count('<H,8,float,H')==2
folder=ROOT/'build/scf-common-opt-vector8';folder.mkdir(exist_ok=True)
src=folder/'kernels.cu';src.write_text(code);output=folder/'native.so';assert not output.exists()
cutlass=ROOT/'resources/assets/data2/syq/stereo-oidn-scf-native-equivalence-20261028/deps/cutlass-d55f6beeebb6df501a250dc82827db97660f06e0'
command=['/usr/local/cuda-12.8/bin/nvcc','-O3','-std=c++17','--shared','-Xcompiler=-fPIC','--fmad=false','-gencode=arch=compute_89,code=sm_89','-I'+str(cutlass/'include'),str(src),'-o',str(output)]
subprocess.run(command,check=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
output.with_suffix('.so.json').write_text(json.dumps(dict(cuda_arch='89',command=command,source_sha256=sha(src),original_source_sha256=sha(source),library_sha256=sha(output),expected_cutlass_commit='d55f6beeebb6df501a250dc82827db97660f06e0',changes=['epilogue vector 4->8 half elements only'],accumulator='FP32',fmad=False),indent=2)+'\n')
print(output)

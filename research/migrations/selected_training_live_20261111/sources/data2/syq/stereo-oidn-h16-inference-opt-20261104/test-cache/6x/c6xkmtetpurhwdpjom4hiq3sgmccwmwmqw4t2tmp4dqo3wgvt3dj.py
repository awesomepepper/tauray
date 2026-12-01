# AOT ID: ['5_inference']
from ctypes import c_void_p, c_long, c_int
import torch
import math
import random
import os
import tempfile
from math import inf, nan
from cmath import nanj
from torch._inductor.hooks import run_intermediate_hooks
from torch._inductor.utils import maybe_profile
from torch._inductor.codegen.memory_planning import _align as align
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.select_algorithm import extern_kernels
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
from torch._C import _cuda_getCurrentRawStream as get_raw_stream

aten = torch.ops.aten
inductor_ops = torch.ops.inductor
_quantized = torch.ops._quantized
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
assert_alignment = torch._C._dynamo.guards.assert_alignment
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
alloc_from_pool = torch.ops.inductor._alloc_from_pool
async_compile = AsyncCompile()
empty_strided_p2p = torch._C._distributed_c10d._SymmetricMemory.empty_strided_p2p


# kernel path: /data2/syq/stereo-oidn-h16-inference-opt-20261104/test-cache/6a/c6az6y2inkecvsgql4scszirnkc6hpwwthqyo5rhctgkidfterux.py
# Topologically Sorted Source Nodes: [max_pool2d, contiguous], Original ATen: [aten.max_pool2d_with_indices, aten.clone]
# Source node to ATen node mapping:
#   contiguous => clone
#   max_pool2d => _low_memory_max_pool_with_offsets
# Graph fragment:
#   %_low_memory_max_pool_with_offsets : [num_users=1] = call_function[target=torch.ops.prims._low_memory_max_pool_with_offsets.default](args = (%arg3_1, [2, 2], [2, 2], [0, 0], [1, 1], False), kwargs = {})
#   %clone : [num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%getitem,), kwargs = {memory_format: torch.contiguous_format})
triton_poi_fused_clone_max_pool2d_with_indices_0 = async_compile.triton('triton_poi_fused_clone_max_pool2d_with_indices_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp16', 'out_ptr0': '*fp16', 'ks0': 'i64', 'ks1': 'i64', 'ks2': 'i64', 'ks3': 'i64', 'ks4': 'i64', 'ks5': 'i64', 'ks6': 'i64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=84, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_clone_max_pool2d_with_indices_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 4, 'num_reduction': 0, 'backend_hash': '29F2B9B886C58616D2BB0E915E350E62F3834460A30F937A653E082AAE8DE289', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_max_pool2d_with_indices_0(in_ptr0, out_ptr0, ks0, ks1, ks2, ks3, ks4, ks5, ks6, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % ks0)
    x1 = ((xindex // ks0) % ks1)
    x2 = ((xindex // ks2) % ks3)
    x3 = xindex // ks4
    tmp0 = tl.load(in_ptr0 + (x0 + 2*ks0*x1 + 2*ks0*ks5*x2 + ks0*ks5*ks6*x3), xmask, eviction_policy='evict_last').to(tl.float32)
    tmp1 = tl.load(in_ptr0 + (ks0 + x0 + 2*ks0*x1 + 2*ks0*ks5*x2 + ks0*ks5*ks6*x3), xmask, eviction_policy='evict_last').to(tl.float32)
    tmp3 = tl.load(in_ptr0 + (x0 + ks0*ks5 + 2*ks0*x1 + 2*ks0*ks5*x2 + ks0*ks5*ks6*x3), xmask, eviction_policy='evict_last').to(tl.float32)
    tmp5 = tl.load(in_ptr0 + (ks0 + x0 + ks0*ks5 + 2*ks0*x1 + 2*ks0*ks5*x2 + ks0*ks5*ks6*x3), xmask, eviction_policy='evict_last').to(tl.float32)
    tmp2 = triton_helpers.maximum(tmp0, tmp1)
    tmp4 = triton_helpers.maximum(tmp2, tmp3)
    tmp6 = triton_helpers.maximum(tmp4, tmp5)
    tl.store(out_ptr0 + (x1 + x2*((1) * ((1) >= (ks1)) + (ks1) * ((ks1) > (1))) + x0*((1) * ((1) >= (ks1)) + (ks1) * ((ks1) > (1)))*((1) * ((1) >= (ks3)) + (ks3) * ((ks3) > (1))) + ks0*x3*((1) * ((1) >= (ks1)) + (ks1) * ((ks1) > (1)))*((1) * ((1) >= (ks3)) + (ks3) * ((ks3) > (1)))), tmp6, xmask)
''', device_str='cuda')


async_compile.wait(globals())
del async_compile

def call(args):
    arg0_1, arg1_1, arg2_1, arg3_1 = args
    args.clear()
    s27 = arg0_1
    s53 = arg1_1
    s0 = arg2_1
    assert_size_stride(arg3_1, (2, s27, s53, s0), (s0*s27*s53, 1, s0*s27, s27))
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        ps0 = s0 // 2
        ps1 = s27*(s0 // 2)
        ps2 = s53 // 2
        ps3 = s27*(s0 // 2)*(s53 // 2)
        buf0 = empty_strided_cuda((2, s27, s53 // 2, s0 // 2), (s27*max(1, s0 // 2)*max(1, s53 // 2), max(1, s0 // 2)*max(1, s53 // 2), max(1, s0 // 2), 1), torch.float16)
        # Topologically Sorted Source Nodes: [max_pool2d, contiguous], Original ATen: [aten.max_pool2d_with_indices, aten.clone]
        triton_poi_fused_clone_max_pool2d_with_indices_0_xnumel = 2*s27*(s0 // 2)*(s53 // 2)
        stream0 = get_raw_stream(0)
        triton_poi_fused_clone_max_pool2d_with_indices_0.run(arg3_1, buf0, s27, ps0, ps1, ps2, ps3, s0, s53, triton_poi_fused_clone_max_pool2d_with_indices_0_xnumel, stream=stream0)
        del arg3_1
    return (buf0, )


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = 80
    arg1_1 = 8
    arg2_1 = 8
    arg3_1 = rand_strided((2, 80, 8, 8), (5120, 1, 640, 80), device='cuda:0', dtype=torch.float16)
    fn = lambda: call([arg0_1, arg1_1, arg2_1, arg3_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)

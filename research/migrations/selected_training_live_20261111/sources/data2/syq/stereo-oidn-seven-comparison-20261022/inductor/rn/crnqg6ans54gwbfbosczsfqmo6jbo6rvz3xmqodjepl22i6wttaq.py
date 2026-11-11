
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'in_ptr14': '*fp32', 'in_ptr15': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=84, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_stack_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 16, 'num_reduction': 0, 'backend_hash': '29F2B9B886C58616D2BB0E915E350E62F3834460A30F937A653E082AAE8DE289', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'tiling_scores': {'x': 26611200}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_stack_13(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, in_ptr15, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 369600
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 420
    x0 = (xindex % 420)
    x2 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 440, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0 + 420*(x1)), tmp4 & xmask, other=0.0)
    tmp6 = 0.0
    tmp7 = triton_helpers.maximum(tmp5, tmp6)
    tmp8 = 1.0
    tmp9 = triton_helpers.minimum(tmp7, tmp8)
    tmp10 = tl.load(in_ptr1 + (x0 + 420*(x1)), tmp4 & xmask, other=0.0)
    tmp11 = tmp9 * tmp10
    tmp12 = tl.load(in_ptr2 + (x0 + 420*(x1)), tmp4 & xmask, other=0.0)
    tmp13 = triton_helpers.maximum(tmp12, tmp6)
    tmp14 = triton_helpers.minimum(tmp13, tmp8)
    tmp15 = tl.load(in_ptr3 + (x0 + 420*(x1)), tmp4 & xmask, other=0.0)
    tmp16 = tmp14 * tmp15
    tmp17 = tmp11 + tmp16
    tmp18 = tl.load(in_ptr4 + (x0 + 420*(x1)), tmp4 & xmask, other=0.0)
    tmp19 = triton_helpers.maximum(tmp18, tmp6)
    tmp20 = triton_helpers.minimum(tmp19, tmp8)
    tmp21 = tl.load(in_ptr5 + (x0 + 420*(x1)), tmp4 & xmask, other=0.0)
    tmp22 = tmp20 * tmp21
    tmp23 = tmp17 + tmp22
    tmp24 = tl.load(in_ptr6 + (x0 + 420*(x1)), tmp4 & xmask, other=0.0)
    tmp25 = triton_helpers.maximum(tmp24, tmp6)
    tmp26 = triton_helpers.minimum(tmp25, tmp8)
    tmp27 = tl.load(in_ptr7 + (x0 + 420*(x1)), tmp4 & xmask, other=0.0)
    tmp28 = tmp26 * tmp27
    tmp29 = tmp23 + tmp28
    tmp30 = tl.full(tmp29.shape, 0.0, tmp29.dtype)
    tmp31 = tl.where(tmp4, tmp29, tmp30)
    tmp32 = tmp0 >= tmp3
    tmp33 = tl.full([1], 880, tl.int64)
    tmp34 = tmp0 < tmp33
    tmp35 = tl.load(in_ptr8 + (x0 + 420*((-440) + x1)), tmp32 & xmask, other=0.0)
    tmp36 = 0.0
    tmp37 = triton_helpers.maximum(tmp35, tmp36)
    tmp38 = 1.0
    tmp39 = triton_helpers.minimum(tmp37, tmp38)
    tmp40 = tl.load(in_ptr9 + (x0 + 420*((-440) + x1)), tmp32 & xmask, other=0.0)
    tmp41 = tmp39 * tmp40
    tmp42 = tl.load(in_ptr10 + (x0 + 420*((-440) + x1)), tmp32 & xmask, other=0.0)
    tmp43 = triton_helpers.maximum(tmp42, tmp36)
    tmp44 = triton_helpers.minimum(tmp43, tmp38)
    tmp45 = tl.load(in_ptr11 + (x0 + 420*((-440) + x1)), tmp32 & xmask, other=0.0)
    tmp46 = tmp44 * tmp45
    tmp47 = tmp41 + tmp46
    tmp48 = tl.load(in_ptr12 + (x0 + 420*((-440) + x1)), tmp32 & xmask, other=0.0)
    tmp49 = triton_helpers.maximum(tmp48, tmp36)
    tmp50 = triton_helpers.minimum(tmp49, tmp38)
    tmp51 = tl.load(in_ptr13 + (x0 + 420*((-440) + x1)), tmp32 & xmask, other=0.0)
    tmp52 = tmp50 * tmp51
    tmp53 = tmp47 + tmp52
    tmp54 = tl.load(in_ptr14 + (x0 + 420*((-440) + x1)), tmp32 & xmask, other=0.0)
    tmp55 = triton_helpers.maximum(tmp54, tmp36)
    tmp56 = triton_helpers.minimum(tmp55, tmp38)
    tmp57 = tl.load(in_ptr15 + (x0 + 420*((-440) + x1)), tmp32 & xmask, other=0.0)
    tmp58 = tmp56 * tmp57
    tmp59 = tmp53 + tmp58
    tmp60 = tl.full(tmp59.shape, 0.0, tmp59.dtype)
    tmp61 = tl.where(tmp32, tmp59, tmp60)
    tmp62 = tl.where(tmp4, tmp31, tmp61)
    tl.store(out_ptr0 + (x2), tmp62, xmask)

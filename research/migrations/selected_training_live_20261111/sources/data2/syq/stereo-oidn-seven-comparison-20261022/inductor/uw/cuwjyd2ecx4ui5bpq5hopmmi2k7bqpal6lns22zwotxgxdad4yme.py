
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'out_ptr4': '*fp32', 'out_ptr5': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=84, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_add_floor_mul_nan_to_num_rsub_sub_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 3, 'num_reduction': 0, 'backend_hash': '29F2B9B886C58616D2BB0E915E350E62F3834460A30F937A653E082AAE8DE289', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'tiling_scores': {'x': 10348800}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_add_floor_mul_nan_to_num_rsub_sub_5(in_ptr0, in_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, xnumel, XBLOCK : tl.constexpr):
    xnumel = 184800
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask)
    tmp31 = tl.load(in_ptr0 + (184800 + x0), xmask)
    tmp2 = tl_math.abs(tmp1)
    tmp3 = tl.full([1], 1e-12, tl.float64)
    tmp4 = tmp2 > tmp3
    tmp5 = tl.full([1], 1.0, tl.float64)
    tmp6 = tl.where(tmp4, tmp1, tmp5)
    tmp7 = (tmp0 / tmp6)
    tmp8 = tl.full([1], 0.5, tl.float64)
    tmp9 = tmp7 * tmp8
    tmp10 = tmp9 + tmp8
    tmp11 = tl.full([1], 1680.0, tl.float64)
    tmp12 = tmp10 * tmp11
    tmp13 = tl.full([1], float("inf"), tl.float64)
    tmp14 = tmp12 == tmp13
    tmp15 = tl.full([1], float("-inf"), tl.float64)
    tmp16 = tmp12 == tmp15
    tmp17 = libdevice.isnan(tmp12).to(tl.int1)
    tmp18 = tl.full([1], -1000000000.0, tl.float64)
    tmp19 = tl.where(tmp17, tmp18, tmp12)
    tmp20 = tl.where(tmp16, tmp18, tmp19)
    tmp21 = tl.full([1], 1000000000.0, tl.float64)
    tmp22 = tl.where(tmp14, tmp21, tmp20)
    tmp23 = tmp22 - tmp8
    tmp24 = libdevice.floor(tmp23)
    tmp25 = tmp24.to(tl.int64)
    tmp26 = tmp25.to(tl.float32)
    tmp27 = 0.5
    tmp28 = tmp26 + tmp27
    tmp29 = tmp28.to(tl.float64)
    tmp30 = tmp12 - tmp29
    tmp32 = (tmp31 / tmp6)
    tmp33 = tmp32 * tmp8
    tmp34 = tmp33 + tmp8
    tmp35 = tmp5 - tmp34
    tmp36 = tl.full([1], 1760.0, tl.float64)
    tmp37 = tmp35 * tmp36
    tmp38 = tmp37 == tmp13
    tmp39 = tmp37 == tmp15
    tmp40 = libdevice.isnan(tmp37).to(tl.int1)
    tmp41 = tl.where(tmp40, tmp18, tmp37)
    tmp42 = tl.where(tmp39, tmp18, tmp41)
    tmp43 = tl.where(tmp38, tmp21, tmp42)
    tmp44 = tmp43 - tmp8
    tmp45 = libdevice.floor(tmp44)
    tmp46 = tmp45.to(tl.int64)
    tmp47 = tmp46.to(tl.float32)
    tmp48 = tmp47 + tmp27
    tmp49 = tmp5 - tmp30
    tmp50 = tmp48.to(tl.float64)
    tmp51 = tmp37 - tmp50
    tmp52 = tmp5 - tmp51
    tmp53 = tmp49 * tmp52
    tmp54 = tmp53.to(tl.float32)
    tmp55 = float("inf")
    tmp56 = tmp54 == tmp55
    tmp57 = float("-inf")
    tmp58 = tmp54 == tmp57
    tmp59 = libdevice.isnan(tmp54).to(tl.int1)
    tmp60 = 0.0
    tmp61 = tl.where(tmp59, tmp60, tmp54)
    tmp62 = -3.4028234663852886e+38
    tmp63 = tl.where(tmp58, tmp62, tmp61)
    tmp64 = 3.4028234663852886e+38
    tmp65 = tl.where(tmp56, tmp64, tmp63)
    tmp66 = tmp30 * tmp52
    tmp67 = tmp66.to(tl.float32)
    tmp68 = tmp67 == tmp55
    tmp69 = tmp67 == tmp57
    tmp70 = libdevice.isnan(tmp67).to(tl.int1)
    tmp71 = tl.where(tmp70, tmp60, tmp67)
    tmp72 = tl.where(tmp69, tmp62, tmp71)
    tmp73 = tl.where(tmp68, tmp64, tmp72)
    tmp74 = tmp49 * tmp51
    tmp75 = tmp74.to(tl.float32)
    tmp76 = tmp75 == tmp55
    tmp77 = tmp75 == tmp57
    tmp78 = libdevice.isnan(tmp75).to(tl.int1)
    tmp79 = tl.where(tmp78, tmp60, tmp75)
    tmp80 = tl.where(tmp77, tmp62, tmp79)
    tmp81 = tl.where(tmp76, tmp64, tmp80)
    tmp82 = tmp30 * tmp51
    tmp83 = tmp82.to(tl.float32)
    tmp84 = tmp83 == tmp55
    tmp85 = tmp83 == tmp57
    tmp86 = libdevice.isnan(tmp83).to(tl.int1)
    tmp87 = tl.where(tmp86, tmp60, tmp83)
    tmp88 = tl.where(tmp85, tmp62, tmp87)
    tmp89 = tl.where(tmp84, tmp64, tmp88)
    tl.store(out_ptr2 + (x0), tmp65, xmask)
    tl.store(out_ptr3 + (x0), tmp73, xmask)
    tl.store(out_ptr4 + (x0), tmp81, xmask)
    tl.store(out_ptr5 + (x0), tmp89, xmask)

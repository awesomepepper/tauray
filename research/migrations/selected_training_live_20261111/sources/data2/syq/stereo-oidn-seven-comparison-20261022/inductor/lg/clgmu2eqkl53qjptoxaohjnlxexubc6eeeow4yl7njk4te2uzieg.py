
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*i64', 'in_ptr3': '*i64', 'in_ptr4': '*fp32', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr4': '*i1', 'out_ptr5': '*fp64', 'out_ptr6': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=84, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_abs_add_all_bitwise_and_eq_ge_index_linalg_vector_norm_lt_maximum_mul_ne_ones_like_sub_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 27, 'num_reduction': 0, 'backend_hash': '29F2B9B886C58616D2BB0E915E350E62F3834460A30F937A653E082AAE8DE289', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_abs_add_all_bitwise_and_eq_ge_index_linalg_vector_norm_lt_maximum_mul_ne_ones_like_sub_1(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, xnumel, XBLOCK : tl.constexpr):
    xnumel = 184800
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (16))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = tl.load(in_ptr1 + (x0), xmask)
    tmp6 = tl.load(in_ptr0 + (17))
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK])
    tmp8 = tl.load(in_ptr1 + (184800 + x0), xmask)
    tmp13 = tl.load(in_ptr0 + (18))
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK])
    tmp15 = tl.load(in_ptr1 + (369600 + x0), xmask)
    tmp20 = tl.load(in_ptr0 + (19))
    tmp21 = tl.broadcast_to(tmp20, [XBLOCK])
    tmp25 = tl.load(in_ptr0 + (20))
    tmp26 = tl.broadcast_to(tmp25, [XBLOCK])
    tmp28 = tl.load(in_ptr0 + (21))
    tmp29 = tl.broadcast_to(tmp28, [XBLOCK])
    tmp32 = tl.load(in_ptr0 + (22))
    tmp33 = tl.broadcast_to(tmp32, [XBLOCK])
    tmp36 = tl.load(in_ptr0 + (23))
    tmp37 = tl.broadcast_to(tmp36, [XBLOCK])
    tmp40 = tl.load(in_ptr0 + (24))
    tmp41 = tl.broadcast_to(tmp40, [XBLOCK])
    tmp43 = tl.load(in_ptr0 + (25))
    tmp44 = tl.broadcast_to(tmp43, [XBLOCK])
    tmp47 = tl.load(in_ptr0 + (26))
    tmp48 = tl.broadcast_to(tmp47, [XBLOCK])
    tmp51 = tl.load(in_ptr0 + (27))
    tmp52 = tl.broadcast_to(tmp51, [XBLOCK])
    tmp55 = tl.load(in_ptr0 + (28))
    tmp56 = tl.broadcast_to(tmp55, [XBLOCK])
    tmp58 = tl.load(in_ptr0 + (29))
    tmp59 = tl.broadcast_to(tmp58, [XBLOCK])
    tmp62 = tl.load(in_ptr0 + (30))
    tmp63 = tl.broadcast_to(tmp62, [XBLOCK])
    tmp66 = tl.load(in_ptr0 + (31))
    tmp67 = tl.broadcast_to(tmp66, [XBLOCK])
    tmp70 = tl.load(in_ptr2 + (x0), xmask)
    tmp76 = tl.load(in_ptr3 + (x0), xmask)
    tmp120 = tl.load(in_ptr5 + (x0), xmask)
    tmp123 = tl.load(in_ptr5 + (184800 + x0), xmask)
    tmp127 = tl.load(in_ptr5 + (369600 + x0), xmask)
    tmp132 = tl.load(in_ptr6 + (x0), xmask)
    tmp135 = tl.load(in_ptr6 + (184800 + x0), xmask)
    tmp139 = tl.load(in_ptr6 + (369600 + x0), xmask)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp3.to(tl.float64)
    tmp5 = tmp1 * tmp4
    tmp9 = tmp8.to(tl.float32)
    tmp10 = tmp9.to(tl.float64)
    tmp11 = tmp7 * tmp10
    tmp12 = tmp5 + tmp11
    tmp16 = tmp15.to(tl.float32)
    tmp17 = tmp16.to(tl.float64)
    tmp18 = tmp14 * tmp17
    tmp19 = tmp12 + tmp18
    tmp22 = tl.full([1], 1.0, tl.float64)
    tmp23 = tmp21 * tmp22
    tmp24 = tmp19 + tmp23
    tmp27 = tmp26 * tmp4
    tmp30 = tmp29 * tmp10
    tmp31 = tmp27 + tmp30
    tmp34 = tmp33 * tmp17
    tmp35 = tmp31 + tmp34
    tmp38 = tmp37 * tmp22
    tmp39 = tmp35 + tmp38
    tmp42 = tmp41 * tmp4
    tmp45 = tmp44 * tmp10
    tmp46 = tmp42 + tmp45
    tmp49 = tmp48 * tmp17
    tmp50 = tmp46 + tmp49
    tmp53 = tmp52 * tmp22
    tmp54 = tmp50 + tmp53
    tmp57 = tmp56 * tmp4
    tmp60 = tmp59 * tmp10
    tmp61 = tmp57 + tmp60
    tmp64 = tmp63 * tmp17
    tmp65 = tmp61 + tmp64
    tmp68 = tmp67 * tmp22
    tmp69 = tmp65 + tmp68
    tmp71 = tl.full([XBLOCK], 1760, tl.int32)
    tmp72 = tmp70 + tmp71
    tmp73 = tmp70 < 0
    tmp74 = tl.where(tmp73, tmp72, tmp70)
    tl.device_assert(((0 <= tmp74) & (tmp74 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp74 < 1760")
    tmp77 = tl.full([XBLOCK], 1680, tl.int32)
    tmp78 = tmp76 + tmp77
    tmp79 = tmp76 < 0
    tmp80 = tl.where(tmp79, tmp78, tmp76)
    tl.device_assert(((0 <= tmp80) & (tmp80 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp80 < 1680")
    tmp82 = tl.load(in_ptr4 + (tmp80 + 1680*tmp74), xmask, eviction_policy='evict_last')
    tmp83 = tmp82 == tmp82
    tmp84 = tl_math.abs(tmp82)
    tmp85 = float("inf")
    tmp86 = tmp84 != tmp85
    tmp87 = tmp83 & tmp86
    tmp88 = 0.0
    tmp89 = tmp82 >= tmp88
    tmp90 = tmp87 & tmp89
    tmp91 = 1.0
    tmp92 = tmp82 < tmp91
    tmp93 = tmp90 & tmp92
    tmp94 = tmp2 == tmp2
    tmp95 = tl_math.abs(tmp2)
    tmp96 = tl.full([1], float("inf"), tl.float64)
    tmp97 = tmp95 != tmp96
    tmp98 = tmp94 & tmp97
    tmp99 = tmp98 == 0
    tmp100 = tmp99.to(tl.int64)
    tmp101 = (tmp100 != 0)
    tmp102 = tmp8 == tmp8
    tmp103 = tl_math.abs(tmp8)
    tmp104 = tmp103 != tmp96
    tmp105 = tmp102 & tmp104
    tmp106 = tmp105 == 0
    tmp107 = tmp106.to(tl.int64)
    tmp108 = (tmp107 != 0)
    tmp109 = tmp101 | tmp108
    tmp110 = tmp15 == tmp15
    tmp111 = tl_math.abs(tmp15)
    tmp112 = tmp111 != tmp96
    tmp113 = tmp110 & tmp112
    tmp114 = tmp113 == 0
    tmp115 = tmp114.to(tl.int64)
    tmp116 = (tmp115 != 0)
    tmp117 = tmp109 | tmp116
    tmp118 = tmp117 == 0
    tmp119 = tmp93 & tmp118
    tmp121 = tmp120 - tmp2
    tmp122 = tmp121 * tmp121
    tmp124 = tmp123 - tmp8
    tmp125 = tmp124 * tmp124
    tmp126 = tmp122 + tmp125
    tmp128 = tmp127 - tmp15
    tmp129 = tmp128 * tmp128
    tmp130 = tmp126 + tmp129
    tmp131 = libdevice.sqrt(tmp130)
    tmp133 = tmp132 - tmp2
    tmp134 = tmp133 * tmp133
    tmp136 = tmp135 - tmp8
    tmp137 = tmp136 * tmp136
    tmp138 = tmp134 + tmp137
    tmp140 = tmp139 - tmp15
    tmp141 = tmp140 * tmp140
    tmp142 = tmp138 + tmp141
    tmp143 = libdevice.sqrt(tmp142)
    tmp144 = triton_helpers.maximum(tmp131, tmp143)
    tmp145 = tmp3 == tmp3
    tmp146 = tl_math.abs(tmp3)
    tmp147 = tmp146 != tmp85
    tmp148 = tmp145 & tmp147
    tmp149 = tmp148 == 0
    tmp150 = tmp149.to(tl.int64)
    tmp151 = (tmp150 != 0)
    tmp152 = tmp9 == tmp9
    tmp153 = tl_math.abs(tmp9)
    tmp154 = tmp153 != tmp85
    tmp155 = tmp152 & tmp154
    tmp156 = tmp155 == 0
    tmp157 = tmp156.to(tl.int64)
    tmp158 = (tmp157 != 0)
    tmp159 = tmp151 | tmp158
    tmp160 = tmp16 == tmp16
    tmp161 = tl_math.abs(tmp16)
    tmp162 = tmp161 != tmp85
    tmp163 = tmp160 & tmp162
    tmp164 = tmp163 == 0
    tmp165 = tmp164.to(tl.int64)
    tmp166 = (tmp165 != 0)
    tmp167 = tmp159 | tmp166
    tmp168 = tmp167 == 0
    tl.store(out_ptr0 + (x0), tmp24, xmask)
    tl.store(out_ptr1 + (x0), tmp39, xmask)
    tl.store(out_ptr2 + (x0), tmp54, xmask)
    tl.store(out_ptr3 + (x0), tmp69, xmask)
    tl.store(out_ptr4 + (x0), tmp119, xmask)
    tl.store(out_ptr5 + (x0), tmp144, xmask)
    tl.store(out_ptr6 + (x0), tmp168, xmask)


import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*fp64', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr5': '*fp64', 'out_ptr6': '*fp64', 'out_ptr7': '*fp64', 'out_ptr9': '*fp64', 'out_ptr10': '*fp64', 'out_ptr11': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=84, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_abs_add_div_gt_mul_scalar_tensor_where_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 28, 'num_reduction': 0, 'backend_hash': '29F2B9B886C58616D2BB0E915E350E62F3834460A30F937A653E082AAE8DE289', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'tiling_scores': {'x': 44352000}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_add_div_gt_mul_scalar_tensor_where_7(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, out_ptr1, out_ptr2, out_ptr3, out_ptr5, out_ptr6, out_ptr7, out_ptr9, out_ptr10, out_ptr11, xnumel, XBLOCK : tl.constexpr):
    xnumel = 184800
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (28))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = tl.load(in_ptr1 + (x0), xmask)
    tmp3 = tl.load(in_ptr2 + (x0), xmask)
    tmp11 = tl.load(in_ptr0 + (29))
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK])
    tmp13 = tl.load(in_ptr3 + (x0), xmask)
    tmp17 = tl.load(in_ptr0 + (30))
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK])
    tmp19 = tl.load(in_ptr4 + (x0), xmask)
    tmp23 = tl.load(in_ptr0 + (31))
    tmp24 = tl.broadcast_to(tmp23, [XBLOCK])
    tmp28 = tl.load(in_ptr0 + (16))
    tmp29 = tl.broadcast_to(tmp28, [XBLOCK])
    tmp31 = tl.load(in_ptr0 + (17))
    tmp32 = tl.broadcast_to(tmp31, [XBLOCK])
    tmp35 = tl.load(in_ptr0 + (18))
    tmp36 = tl.broadcast_to(tmp35, [XBLOCK])
    tmp39 = tl.load(in_ptr0 + (19))
    tmp40 = tl.broadcast_to(tmp39, [XBLOCK])
    tmp47 = tl.load(in_ptr0 + (20))
    tmp48 = tl.broadcast_to(tmp47, [XBLOCK])
    tmp50 = tl.load(in_ptr0 + (21))
    tmp51 = tl.broadcast_to(tmp50, [XBLOCK])
    tmp54 = tl.load(in_ptr0 + (22))
    tmp55 = tl.broadcast_to(tmp54, [XBLOCK])
    tmp58 = tl.load(in_ptr0 + (23))
    tmp59 = tl.broadcast_to(tmp58, [XBLOCK])
    tmp63 = tl.load(in_ptr0 + (24))
    tmp64 = tl.broadcast_to(tmp63, [XBLOCK])
    tmp66 = tl.load(in_ptr0 + (25))
    tmp67 = tl.broadcast_to(tmp66, [XBLOCK])
    tmp70 = tl.load(in_ptr0 + (26))
    tmp71 = tl.broadcast_to(tmp70, [XBLOCK])
    tmp74 = tl.load(in_ptr0 + (27))
    tmp75 = tl.broadcast_to(tmp74, [XBLOCK])
    tmp79 = tl.load(in_ptr5 + (x0), xmask)
    tmp80 = tl.load(in_ptr6 + (x0), xmask)
    tmp86 = tl.load(in_ptr7 + (x0), xmask)
    tmp90 = tl.load(in_ptr8 + (x0), xmask)
    tmp124 = tl.load(in_ptr9 + (x0), xmask)
    tmp125 = tl.load(in_ptr10 + (x0), xmask)
    tmp131 = tl.load(in_ptr11 + (x0), xmask)
    tmp135 = tl.load(in_ptr12 + (x0), xmask)
    tmp4 = tl_math.abs(tmp3)
    tmp5 = tl.full([1], 1e-12, tl.float64)
    tmp6 = tmp4 > tmp5
    tmp7 = tl.full([1], 1.0, tl.float64)
    tmp8 = tl.where(tmp6, tmp3, tmp7)
    tmp9 = (tmp2 / tmp8)
    tmp10 = tmp1 * tmp9
    tmp14 = (tmp13 / tmp8)
    tmp15 = tmp12 * tmp14
    tmp16 = tmp10 + tmp15
    tmp20 = (tmp19 / tmp8)
    tmp21 = tmp18 * tmp20
    tmp22 = tmp16 + tmp21
    tmp25 = (tmp3 / tmp8)
    tmp26 = tmp24 * tmp25
    tmp27 = tmp22 + tmp26
    tmp30 = tmp29 * tmp9
    tmp33 = tmp32 * tmp14
    tmp34 = tmp30 + tmp33
    tmp37 = tmp36 * tmp20
    tmp38 = tmp34 + tmp37
    tmp41 = tmp40 * tmp25
    tmp42 = tmp38 + tmp41
    tmp43 = tl_math.abs(tmp27)
    tmp44 = tmp43 > tmp5
    tmp45 = tl.where(tmp44, tmp27, tmp7)
    tmp46 = (tmp42 / tmp45)
    tmp49 = tmp48 * tmp9
    tmp52 = tmp51 * tmp14
    tmp53 = tmp49 + tmp52
    tmp56 = tmp55 * tmp20
    tmp57 = tmp53 + tmp56
    tmp60 = tmp59 * tmp25
    tmp61 = tmp57 + tmp60
    tmp62 = (tmp61 / tmp45)
    tmp65 = tmp64 * tmp9
    tmp68 = tmp67 * tmp14
    tmp69 = tmp65 + tmp68
    tmp72 = tmp71 * tmp20
    tmp73 = tmp69 + tmp72
    tmp76 = tmp75 * tmp25
    tmp77 = tmp73 + tmp76
    tmp78 = (tmp77 / tmp45)
    tmp81 = tl_math.abs(tmp80)
    tmp82 = tmp81 > tmp5
    tmp83 = tl.where(tmp82, tmp80, tmp7)
    tmp84 = (tmp79 / tmp83)
    tmp85 = tmp1 * tmp84
    tmp87 = (tmp86 / tmp83)
    tmp88 = tmp12 * tmp87
    tmp89 = tmp85 + tmp88
    tmp91 = (tmp90 / tmp83)
    tmp92 = tmp18 * tmp91
    tmp93 = tmp89 + tmp92
    tmp94 = (tmp80 / tmp83)
    tmp95 = tmp24 * tmp94
    tmp96 = tmp93 + tmp95
    tmp97 = tmp29 * tmp84
    tmp98 = tmp32 * tmp87
    tmp99 = tmp97 + tmp98
    tmp100 = tmp36 * tmp91
    tmp101 = tmp99 + tmp100
    tmp102 = tmp40 * tmp94
    tmp103 = tmp101 + tmp102
    tmp104 = tl_math.abs(tmp96)
    tmp105 = tmp104 > tmp5
    tmp106 = tl.where(tmp105, tmp96, tmp7)
    tmp107 = (tmp103 / tmp106)
    tmp108 = tmp48 * tmp84
    tmp109 = tmp51 * tmp87
    tmp110 = tmp108 + tmp109
    tmp111 = tmp55 * tmp91
    tmp112 = tmp110 + tmp111
    tmp113 = tmp59 * tmp94
    tmp114 = tmp112 + tmp113
    tmp115 = (tmp114 / tmp106)
    tmp116 = tmp64 * tmp84
    tmp117 = tmp67 * tmp87
    tmp118 = tmp116 + tmp117
    tmp119 = tmp71 * tmp91
    tmp120 = tmp118 + tmp119
    tmp121 = tmp75 * tmp94
    tmp122 = tmp120 + tmp121
    tmp123 = (tmp122 / tmp106)
    tmp126 = tl_math.abs(tmp125)
    tmp127 = tmp126 > tmp5
    tmp128 = tl.where(tmp127, tmp125, tmp7)
    tmp129 = (tmp124 / tmp128)
    tmp130 = tmp1 * tmp129
    tmp132 = (tmp131 / tmp128)
    tmp133 = tmp12 * tmp132
    tmp134 = tmp130 + tmp133
    tmp136 = (tmp135 / tmp128)
    tmp137 = tmp18 * tmp136
    tmp138 = tmp134 + tmp137
    tmp139 = (tmp125 / tmp128)
    tmp140 = tmp24 * tmp139
    tmp141 = tmp138 + tmp140
    tmp142 = tmp29 * tmp129
    tmp143 = tmp32 * tmp132
    tmp144 = tmp142 + tmp143
    tmp145 = tmp36 * tmp136
    tmp146 = tmp144 + tmp145
    tmp147 = tmp40 * tmp139
    tmp148 = tmp146 + tmp147
    tmp149 = tl_math.abs(tmp141)
    tmp150 = tmp149 > tmp5
    tmp151 = tl.where(tmp150, tmp141, tmp7)
    tmp152 = (tmp148 / tmp151)
    tmp153 = tmp48 * tmp129
    tmp154 = tmp51 * tmp132
    tmp155 = tmp153 + tmp154
    tmp156 = tmp55 * tmp136
    tmp157 = tmp155 + tmp156
    tmp158 = tmp59 * tmp139
    tmp159 = tmp157 + tmp158
    tmp160 = (tmp159 / tmp151)
    tmp161 = tmp64 * tmp129
    tmp162 = tmp67 * tmp132
    tmp163 = tmp161 + tmp162
    tmp164 = tmp71 * tmp136
    tmp165 = tmp163 + tmp164
    tmp166 = tmp75 * tmp139
    tmp167 = tmp165 + tmp166
    tmp168 = (tmp167 / tmp151)
    tl.store(out_ptr1 + (x0), tmp46, xmask)
    tl.store(out_ptr2 + (x0), tmp62, xmask)
    tl.store(out_ptr3 + (x0), tmp78, xmask)
    tl.store(out_ptr5 + (x0), tmp107, xmask)
    tl.store(out_ptr6 + (x0), tmp115, xmask)
    tl.store(out_ptr7 + (x0), tmp123, xmask)
    tl.store(out_ptr9 + (x0), tmp152, xmask)
    tl.store(out_ptr10 + (x0), tmp160, xmask)
    tl.store(out_ptr11 + (x0), tmp168, xmask)

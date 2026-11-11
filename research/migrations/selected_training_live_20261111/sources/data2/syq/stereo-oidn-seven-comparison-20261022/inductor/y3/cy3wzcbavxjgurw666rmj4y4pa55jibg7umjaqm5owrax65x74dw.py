
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_out_ptr1': '*i1', 'in_out_ptr2': '*i1', 'in_out_ptr3': '*fp32', 'in_out_ptr4': '*fp32', 'in_out_ptr5': '*fp32', 'in_out_ptr6': '*fp32', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*i64', 'in_ptr3': '*i64', 'in_ptr4': '*fp32', 'in_ptr5': '*fp64', 'in_ptr6': '*i64', 'in_ptr7': '*i64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*fp64', 'in_ptr11': '*fp64', 'in_ptr12': '*i32', 'in_ptr13': '*i64', 'in_ptr14': '*i64', 'in_ptr15': '*fp32', 'in_ptr16': '*fp64', 'in_ptr17': '*fp64', 'in_ptr18': '*fp64', 'in_ptr19': '*fp64', 'in_ptr20': '*i64', 'in_ptr21': '*i64', 'in_ptr22': '*fp64', 'in_ptr23': '*fp64', 'in_ptr24': '*fp64', 'in_ptr25': '*fp32', 'in_ptr26': '*i64', 'in_ptr27': '*i64', 'in_ptr28': '*i1', 'in_ptr29': '*fp32', 'in_ptr30': '*fp32', 'in_ptr31': '*fp64', 'in_ptr32': '*fp32', 'out_ptr0': '*fp64', 'out_ptr1': '*fp64', 'out_ptr2': '*fp64', 'out_ptr3': '*fp64', 'out_ptr5': '*i1', 'out_ptr19': '*fp64', 'out_ptr20': '*fp64', 'out_ptr21': '*fp64', 'out_ptr23': '*fp64', 'out_ptr24': '*fp64', 'out_ptr25': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=84, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]], (24,): [['tt.divisibility', 16]], (25,): [['tt.divisibility', 16]], (26,): [['tt.divisibility', 16]], (27,): [['tt.divisibility', 16]], (28,): [['tt.divisibility', 16]], (29,): [['tt.divisibility', 16]], (30,): [['tt.divisibility', 16]], (31,): [['tt.divisibility', 16]], (32,): [['tt.divisibility', 16]], (33,): [['tt.divisibility', 16]], (34,): [['tt.divisibility', 16]], (35,): [['tt.divisibility', 16]], (36,): [['tt.divisibility', 16]], (37,): [['tt.divisibility', 16]], (38,): [['tt.divisibility', 16]], (39,): [['tt.divisibility', 16]], (40,): [['tt.divisibility', 16]], (41,): [['tt.divisibility', 16]], (42,): [['tt.divisibility', 16]], (43,): [['tt.divisibility', 16]], (44,): [['tt.divisibility', 16]], (45,): [['tt.divisibility', 16]], (46,): [['tt.divisibility', 16]], (47,): [['tt.divisibility', 16]], (48,): [['tt.divisibility', 16]], (49,): [['tt.divisibility', 16]], (50,): [['tt.divisibility', 16]], (51,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_clamp_min_div_eq_exp_ge_gt_index_le_linalg_vector_norm_lt_maximum_mul_ne_neg_ones_like_rsub_scalar_tensor_sub_sum_where_8', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2', 'in_out_ptr3', 'in_out_ptr4', 'in_out_ptr5', 'in_out_ptr6'], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 99, 'num_reduction': 0, 'backend_hash': '29F2B9B886C58616D2BB0E915E350E62F3834460A30F937A653E082AAE8DE289', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_clamp_min_div_eq_exp_ge_gt_index_le_linalg_vector_norm_lt_maximum_mul_ne_neg_ones_like_rsub_scalar_tensor_sub_sum_where_8(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_out_ptr3, in_out_ptr4, in_out_ptr5, in_out_ptr6, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, in_ptr15, in_ptr16, in_ptr17, in_ptr18, in_ptr19, in_ptr20, in_ptr21, in_ptr22, in_ptr23, in_ptr24, in_ptr25, in_ptr26, in_ptr27, in_ptr28, in_ptr29, in_ptr30, in_ptr31, in_ptr32, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr5, out_ptr19, out_ptr20, out_ptr21, out_ptr23, out_ptr24, out_ptr25, xnumel, XBLOCK : tl.constexpr):
    xnumel = 184800
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = tl.load(in_ptr1 + (x0), xmask)
    tmp6 = tl.load(in_ptr0 + (1))
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK])
    tmp8 = tl.load(in_ptr1 + (184800 + x0), xmask)
    tmp13 = tl.load(in_ptr0 + (2))
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK])
    tmp15 = tl.load(in_ptr1 + (369600 + x0), xmask)
    tmp20 = tl.load(in_ptr0 + (3))
    tmp21 = tl.broadcast_to(tmp20, [XBLOCK])
    tmp25 = tl.load(in_ptr0 + (4))
    tmp26 = tl.broadcast_to(tmp25, [XBLOCK])
    tmp28 = tl.load(in_ptr0 + (5))
    tmp29 = tl.broadcast_to(tmp28, [XBLOCK])
    tmp32 = tl.load(in_ptr0 + (6))
    tmp33 = tl.broadcast_to(tmp32, [XBLOCK])
    tmp36 = tl.load(in_ptr0 + (7))
    tmp37 = tl.broadcast_to(tmp36, [XBLOCK])
    tmp40 = tl.load(in_ptr0 + (8))
    tmp41 = tl.broadcast_to(tmp40, [XBLOCK])
    tmp43 = tl.load(in_ptr0 + (9))
    tmp44 = tl.broadcast_to(tmp43, [XBLOCK])
    tmp47 = tl.load(in_ptr0 + (10))
    tmp48 = tl.broadcast_to(tmp47, [XBLOCK])
    tmp51 = tl.load(in_ptr0 + (11))
    tmp52 = tl.broadcast_to(tmp51, [XBLOCK])
    tmp55 = tl.load(in_ptr0 + (12))
    tmp56 = tl.broadcast_to(tmp55, [XBLOCK])
    tmp58 = tl.load(in_ptr0 + (13))
    tmp59 = tl.broadcast_to(tmp58, [XBLOCK])
    tmp62 = tl.load(in_ptr0 + (14))
    tmp63 = tl.broadcast_to(tmp62, [XBLOCK])
    tmp66 = tl.load(in_ptr0 + (15))
    tmp67 = tl.broadcast_to(tmp66, [XBLOCK])
    tmp70 = tl.load(in_ptr2 + (x0), xmask)
    tmp78 = tl.load(in_ptr3 + (x0), xmask)
    tmp96 = tl.load(in_ptr5 + (x0), xmask)
    tmp105 = tl.load(in_ptr5 + (184800 + x0), xmask)
    tmp114 = tl.load(in_ptr5 + (369600 + x0), xmask)
    tmp125 = tl.load(in_ptr6 + (x0), xmask)
    tmp130 = tl.load(in_ptr7 + (x0), xmask)
    tmp169 = tl.load(in_ptr8 + (16))
    tmp170 = tl.broadcast_to(tmp169, [XBLOCK])
    tmp181 = tl.load(in_ptr8 + (17))
    tmp182 = tl.broadcast_to(tmp181, [XBLOCK])
    tmp191 = tl.load(in_ptr8 + (18))
    tmp192 = tl.broadcast_to(tmp191, [XBLOCK])
    tmp196 = tl.load(in_ptr8 + (19))
    tmp197 = tl.broadcast_to(tmp196, [XBLOCK])
    tmp212 = tl.load(in_ptr8 + (28))
    tmp213 = tl.broadcast_to(tmp212, [XBLOCK])
    tmp215 = tl.load(in_ptr8 + (29))
    tmp216 = tl.broadcast_to(tmp215, [XBLOCK])
    tmp219 = tl.load(in_ptr8 + (30))
    tmp220 = tl.broadcast_to(tmp219, [XBLOCK])
    tmp223 = tl.load(in_ptr8 + (31))
    tmp224 = tl.broadcast_to(tmp223, [XBLOCK])
    tmp232 = tl.load(in_ptr8 + (20))
    tmp233 = tl.broadcast_to(tmp232, [XBLOCK])
    tmp235 = tl.load(in_ptr8 + (21))
    tmp236 = tl.broadcast_to(tmp235, [XBLOCK])
    tmp239 = tl.load(in_ptr8 + (22))
    tmp240 = tl.broadcast_to(tmp239, [XBLOCK])
    tmp243 = tl.load(in_ptr8 + (23))
    tmp244 = tl.broadcast_to(tmp243, [XBLOCK])
    tmp252 = tl.load(in_ptr8 + (24))
    tmp253 = tl.broadcast_to(tmp252, [XBLOCK])
    tmp255 = tl.load(in_ptr8 + (25))
    tmp256 = tl.broadcast_to(tmp255, [XBLOCK])
    tmp259 = tl.load(in_ptr8 + (26))
    tmp260 = tl.broadcast_to(tmp259, [XBLOCK])
    tmp263 = tl.load(in_ptr8 + (27))
    tmp264 = tl.broadcast_to(tmp263, [XBLOCK])
    tmp272 = tl.load(in_ptr9 + (x0), xmask)
    tmp275 = tl.load(in_ptr9 + (184800 + x0), xmask)
    tmp279 = tl.load(in_ptr9 + (369600 + x0), xmask)
    tmp284 = tl.load(in_ptr10 + (x0), xmask)
    tmp287 = tl.load(in_ptr10 + (184800 + x0), xmask)
    tmp291 = tl.load(in_ptr10 + (369600 + x0), xmask)
    tmp298 = tl.load(in_ptr11 + (x0), xmask)
    tmp303 = tl.load(in_ptr11 + (184800 + x0), xmask)
    tmp309 = tl.load(in_ptr11 + (369600 + x0), xmask)
    tmp315 = tl.load(in_out_ptr0 + (x0), xmask).to(tl.int1)
    tmp340 = tl.load(in_ptr13 + (x0), xmask)
    tmp346 = tl.load(in_ptr14 + (x0), xmask)
    tmp358 = tl.load(in_ptr16 + (28))
    tmp359 = tl.broadcast_to(tmp358, [XBLOCK])
    tmp366 = tl.load(in_ptr16 + (29))
    tmp367 = tl.broadcast_to(tmp366, [XBLOCK])
    tmp371 = tl.load(in_ptr16 + (30))
    tmp372 = tl.broadcast_to(tmp371, [XBLOCK])
    tmp376 = tl.load(in_ptr16 + (31))
    tmp377 = tl.broadcast_to(tmp376, [XBLOCK])
    tmp381 = tl.load(in_ptr16 + (16))
    tmp382 = tl.broadcast_to(tmp381, [XBLOCK])
    tmp384 = tl.load(in_ptr16 + (17))
    tmp385 = tl.broadcast_to(tmp384, [XBLOCK])
    tmp388 = tl.load(in_ptr16 + (18))
    tmp389 = tl.broadcast_to(tmp388, [XBLOCK])
    tmp392 = tl.load(in_ptr16 + (19))
    tmp393 = tl.broadcast_to(tmp392, [XBLOCK])
    tmp400 = tl.load(in_ptr16 + (20))
    tmp401 = tl.broadcast_to(tmp400, [XBLOCK])
    tmp403 = tl.load(in_ptr16 + (21))
    tmp404 = tl.broadcast_to(tmp403, [XBLOCK])
    tmp407 = tl.load(in_ptr16 + (22))
    tmp408 = tl.broadcast_to(tmp407, [XBLOCK])
    tmp411 = tl.load(in_ptr16 + (23))
    tmp412 = tl.broadcast_to(tmp411, [XBLOCK])
    tmp416 = tl.load(in_ptr16 + (24))
    tmp417 = tl.broadcast_to(tmp416, [XBLOCK])
    tmp419 = tl.load(in_ptr16 + (25))
    tmp420 = tl.broadcast_to(tmp419, [XBLOCK])
    tmp423 = tl.load(in_ptr16 + (26))
    tmp424 = tl.broadcast_to(tmp423, [XBLOCK])
    tmp427 = tl.load(in_ptr16 + (27))
    tmp428 = tl.broadcast_to(tmp427, [XBLOCK])
    tmp473 = tl.load(in_ptr17 + (x0), xmask)
    tmp474 = tl.load(in_ptr18 + (x0), xmask)
    tmp477 = tl.load(in_ptr17 + (184800 + x0), xmask)
    tmp478 = tl.load(in_ptr18 + (184800 + x0), xmask)
    tmp482 = tl.load(in_ptr17 + (369600 + x0), xmask)
    tmp483 = tl.load(in_ptr18 + (369600 + x0), xmask)
    tmp488 = tl.load(in_ptr19 + (x0), xmask)
    tmp491 = tl.load(in_ptr19 + (184800 + x0), xmask)
    tmp495 = tl.load(in_ptr19 + (369600 + x0), xmask)
    tmp513 = tl.load(in_ptr20 + (x0), xmask)
    tmp519 = tl.load(in_ptr21 + (x0), xmask)
    tmp533 = tl.load(in_ptr22 + (x0), xmask)
    tmp541 = tl.load(in_ptr22 + (184800 + x0), xmask)
    tmp550 = tl.load(in_ptr22 + (369600 + x0), xmask)
    tmp595 = tl.load(in_ptr23 + (x0), xmask)
    tmp598 = tl.load(in_ptr23 + (184800 + x0), xmask)
    tmp602 = tl.load(in_ptr23 + (369600 + x0), xmask)
    tmp607 = tl.load(in_ptr24 + (x0), xmask)
    tmp610 = tl.load(in_ptr24 + (184800 + x0), xmask)
    tmp614 = tl.load(in_ptr24 + (369600 + x0), xmask)
    tmp632 = tl.load(in_out_ptr1 + (x0), xmask).to(tl.int1)
    tmp654 = tl.load(in_out_ptr2 + (x0), xmask).to(tl.int1)
    tmp694 = tl.load(in_ptr26 + (x0), xmask)
    tmp700 = tl.load(in_ptr27 + (x0), xmask)
    tmp773 = tl.load(in_ptr28 + (x0), xmask).to(tl.int1)
    tmp782 = tl.load(in_ptr29 + (x0), xmask)
    tmp786 = tl.load(in_ptr30 + (x0), xmask)
    tmp787 = tl.load(in_ptr31 + (x0), xmask)
    tmp815 = tl.load(in_ptr32 + (x0), xmask)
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
    tmp71 = tl.full([1], 1759, tl.int64)
    tmp72 = triton_helpers.minimum(tmp70, tmp71)
    tmp73 = tl.full([XBLOCK], 1760, tl.int32)
    tmp74 = tmp72 + tmp73
    tmp75 = tmp72 < 0
    tmp76 = tl.where(tmp75, tmp74, tmp72)
    tl.device_assert(((0 <= tmp76) & (tmp76 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp76 < 1760")
    tmp79 = tl.full([XBLOCK], 1680, tl.int32)
    tmp80 = tmp78 + tmp79
    tmp81 = tmp78 < 0
    tmp82 = tl.where(tmp81, tmp80, tmp78)
    tl.device_assert(((0 <= tmp82) & (tmp82 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp82 < 1680")
    tmp84 = tl.load(in_ptr4 + (59136000 + tmp82 + 1680*tmp76), xmask, eviction_policy='evict_last')
    tmp85 = tmp84 == tmp84
    tmp86 = tl_math.abs(tmp84)
    tmp87 = float("inf")
    tmp88 = tmp86 != tmp87
    tmp89 = tmp85 & tmp88
    tmp90 = 0.0
    tmp91 = tmp84 >= tmp90
    tmp92 = tmp89 & tmp91
    tmp93 = 1.0
    tmp94 = tmp84 < tmp93
    tmp95 = tmp92 & tmp94
    tmp97 = tmp96 == tmp96
    tmp98 = tl_math.abs(tmp96)
    tmp99 = tl.full([1], float("inf"), tl.float64)
    tmp100 = tmp98 != tmp99
    tmp101 = tmp97 & tmp100
    tmp102 = tmp101 == 0
    tmp103 = tmp102.to(tl.int64)
    tmp104 = (tmp103 != 0)
    tmp106 = tmp105 == tmp105
    tmp107 = tl_math.abs(tmp105)
    tmp108 = tmp107 != tmp99
    tmp109 = tmp106 & tmp108
    tmp110 = tmp109 == 0
    tmp111 = tmp110.to(tl.int64)
    tmp112 = (tmp111 != 0)
    tmp113 = tmp104 | tmp112
    tmp115 = tmp114 == tmp114
    tmp116 = tl_math.abs(tmp114)
    tmp117 = tmp116 != tmp99
    tmp118 = tmp115 & tmp117
    tmp119 = tmp118 == 0
    tmp120 = tmp119.to(tl.int64)
    tmp121 = (tmp120 != 0)
    tmp122 = tmp113 | tmp121
    tmp123 = tmp122 == 0
    tmp124 = tmp95 & tmp123
    tmp126 = tmp125 + tmp73
    tmp127 = tmp125 < 0
    tmp128 = tl.where(tmp127, tmp126, tmp125)
    tl.device_assert(((0 <= tmp128) & (tmp128 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp128 < 1760")
    tmp131 = tmp130 + tmp79
    tmp132 = tmp130 < 0
    tmp133 = tl.where(tmp132, tmp131, tmp130)
    tl.device_assert(((0 <= tmp133) & (tmp133 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp133 < 1680")
    tmp135 = tl.load(in_ptr4 + (59136000 + tmp133 + 1680*tmp128), xmask, eviction_policy='evict_last')
    tmp136 = tmp135 == tmp135
    tmp137 = tl_math.abs(tmp135)
    tmp138 = tmp137 != tmp87
    tmp139 = tmp136 & tmp138
    tmp140 = tmp135 >= tmp90
    tmp141 = tmp139 & tmp140
    tmp142 = tmp135 < tmp93
    tmp143 = tmp141 & tmp142
    tmp144 = tmp2 == tmp2
    tmp145 = tl_math.abs(tmp2)
    tmp146 = tmp145 != tmp99
    tmp147 = tmp144 & tmp146
    tmp148 = tmp147 == 0
    tmp149 = tmp148.to(tl.int64)
    tmp150 = (tmp149 != 0)
    tmp151 = tmp8 == tmp8
    tmp152 = tl_math.abs(tmp8)
    tmp153 = tmp152 != tmp99
    tmp154 = tmp151 & tmp153
    tmp155 = tmp154 == 0
    tmp156 = tmp155.to(tl.int64)
    tmp157 = (tmp156 != 0)
    tmp158 = tmp150 | tmp157
    tmp159 = tmp15 == tmp15
    tmp160 = tl_math.abs(tmp15)
    tmp161 = tmp160 != tmp99
    tmp162 = tmp159 & tmp161
    tmp163 = tmp162 == 0
    tmp164 = tmp163.to(tl.int64)
    tmp165 = (tmp164 != 0)
    tmp166 = tmp158 | tmp165
    tmp167 = tmp166 == 0
    tmp168 = tmp143 & tmp167
    tmp171 = tmp130.to(tl.float64)
    tmp172 = tl.full([1], 0.5, tl.float64)
    tmp173 = tmp171 + tmp172
    tmp174 = tmp173 + tmp22
    tmp175 = tl.full([1], 0.0005952380952380953, tl.float64)
    tmp176 = tmp174 * tmp175
    tmp177 = tl.full([1], 2.0, tl.float64)
    tmp178 = tmp176 * tmp177
    tmp179 = tmp178 - tmp22
    tmp180 = tmp170 * tmp179
    tmp183 = tmp125.to(tl.float64)
    tmp184 = tmp183 + tmp172
    tmp185 = tl.full([1], 0.0005681818181818182, tl.float64)
    tmp186 = tmp184 * tmp185
    tmp187 = tmp186 * tmp177
    tmp188 = tmp22 - tmp187
    tmp189 = tmp182 * tmp188
    tmp190 = tmp180 + tmp189
    tmp193 = tmp135.to(tl.float64)
    tmp194 = tmp192 * tmp193
    tmp195 = tmp190 + tmp194
    tmp198 = tmp197 * tmp22
    tmp199 = tmp195 + tmp198
    tmp200 = tmp173 * tmp175
    tmp201 = tmp200 * tmp177
    tmp202 = tmp201 - tmp22
    tmp203 = tmp170 * tmp202
    tmp204 = tmp184 + tmp22
    tmp205 = tmp204 * tmp185
    tmp206 = tmp205 * tmp177
    tmp207 = tmp22 - tmp206
    tmp208 = tmp182 * tmp207
    tmp209 = tmp203 + tmp208
    tmp210 = tmp209 + tmp194
    tmp211 = tmp210 + tmp198
    tmp214 = tmp213 * tmp179
    tmp217 = tmp216 * tmp188
    tmp218 = tmp214 + tmp217
    tmp221 = tmp220 * tmp193
    tmp222 = tmp218 + tmp221
    tmp225 = tmp224 * tmp22
    tmp226 = tmp222 + tmp225
    tmp227 = tmp213 * tmp202
    tmp228 = tmp216 * tmp207
    tmp229 = tmp227 + tmp228
    tmp230 = tmp229 + tmp221
    tmp231 = tmp230 + tmp225
    tmp234 = tmp233 * tmp179
    tmp237 = tmp236 * tmp188
    tmp238 = tmp234 + tmp237
    tmp241 = tmp240 * tmp193
    tmp242 = tmp238 + tmp241
    tmp245 = tmp244 * tmp22
    tmp246 = tmp242 + tmp245
    tmp247 = tmp233 * tmp202
    tmp248 = tmp236 * tmp207
    tmp249 = tmp247 + tmp248
    tmp250 = tmp249 + tmp241
    tmp251 = tmp250 + tmp245
    tmp254 = tmp253 * tmp179
    tmp257 = tmp256 * tmp188
    tmp258 = tmp254 + tmp257
    tmp261 = tmp260 * tmp193
    tmp262 = tmp258 + tmp261
    tmp265 = tmp264 * tmp22
    tmp266 = tmp262 + tmp265
    tmp267 = tmp253 * tmp202
    tmp268 = tmp256 * tmp207
    tmp269 = tmp267 + tmp268
    tmp270 = tmp269 + tmp261
    tmp271 = tmp270 + tmp265
    tmp273 = tmp272 - tmp96
    tmp274 = tmp273 * tmp273
    tmp276 = tmp275 - tmp105
    tmp277 = tmp276 * tmp276
    tmp278 = tmp274 + tmp277
    tmp280 = tmp279 - tmp114
    tmp281 = tmp280 * tmp280
    tmp282 = tmp278 + tmp281
    tmp283 = libdevice.sqrt(tmp282)
    tmp285 = tmp284 - tmp96
    tmp286 = tmp285 * tmp285
    tmp288 = tmp287 - tmp105
    tmp289 = tmp288 * tmp288
    tmp290 = tmp286 + tmp289
    tmp292 = tmp291 - tmp114
    tmp293 = tmp292 * tmp292
    tmp294 = tmp290 + tmp293
    tmp295 = libdevice.sqrt(tmp294)
    tmp296 = triton_helpers.maximum(tmp283, tmp295)
    tmp297 = tmp96.to(tl.float32)
    tmp299 = tmp298.to(tl.float32)
    tmp300 = tmp297 - tmp299
    tmp301 = tmp300 * tmp300
    tmp302 = tmp105.to(tl.float32)
    tmp304 = tmp303.to(tl.float32)
    tmp305 = tmp302 - tmp304
    tmp306 = tmp305 * tmp305
    tmp307 = tmp301 + tmp306
    tmp308 = tmp114.to(tl.float32)
    tmp310 = tmp309.to(tl.float32)
    tmp311 = tmp308 - tmp310
    tmp312 = tmp311 * tmp311
    tmp313 = tmp307 + tmp312
    tmp314 = libdevice.sqrt(tmp313)
    tmp316 = tmp296 == tmp296
    tmp317 = tl_math.abs(tmp296)
    tmp318 = tmp317 != tmp99
    tmp319 = tmp316 & tmp318
    tmp320 = tmp124 & tmp319
    tmp321 = tl.full([1], 1e-10, tl.float64)
    tmp322 = tmp296 > tmp321
    tmp323 = tmp320 & tmp322
    tmp324 = tmp315 & tmp323
    tmp325 = tl.load(in_ptr12 + (59136000 + 2*tmp82 + 3360*tmp76), xmask, eviction_policy='evict_last')
    tmp326 = tl.load(in_ptr12 + (2*tmp133 + 3360*tmp128), xmask, eviction_policy='evict_last')
    tmp327 = tmp325 == tmp326
    tmp328 = tmp327 == 0
    tmp329 = tmp328.to(tl.int64)
    tmp330 = (tmp329 != 0)
    tmp331 = tl.load(in_ptr12 + (59136001 + 2*tmp82 + 3360*tmp76), xmask, eviction_policy='evict_last')
    tmp332 = tl.load(in_ptr12 + (1 + 2*tmp133 + 3360*tmp128), xmask, eviction_policy='evict_last')
    tmp333 = tmp331 == tmp332
    tmp334 = tmp333 == 0
    tmp335 = tmp334.to(tl.int64)
    tmp336 = (tmp335 != 0)
    tmp337 = tmp330 | tmp336
    tmp338 = tmp337 == 0
    tmp339 = tmp324 & tmp338
    tmp341 = triton_helpers.minimum(tmp340, tmp71)
    tmp342 = tmp341 + tmp73
    tmp343 = tmp341 < 0
    tmp344 = tl.where(tmp343, tmp342, tmp341)
    tl.device_assert(((0 <= tmp344) & (tmp344 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp344 < 1760")
    tmp347 = tmp346 + tmp79
    tmp348 = tmp346 < 0
    tmp349 = tl.where(tmp348, tmp347, tmp346)
    tl.device_assert(((0 <= tmp349) & (tmp349 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp349 < 1680")
    tmp351 = tl.load(in_ptr15 + (59136001 + 4*tmp349 + 6720*tmp344), xmask, eviction_policy='evict_last')
    tmp352 = tl.load(in_ptr15 + (1 + 4*tmp133 + 6720*tmp128), xmask, eviction_policy='evict_last')
    tmp353 = tmp351 - tmp352
    tmp354 = tl_math.abs(tmp353)
    tmp355 = tl.load(in_ptr15 + (59136001 + 4*tmp82 + 6720*tmp76), xmask, eviction_policy='evict_last')
    tmp356 = tmp355 - tmp352
    tmp357 = tl_math.abs(tmp356)
    tmp360 = tl_math.abs(tmp226)
    tmp361 = tl.full([1], 1e-12, tl.float64)
    tmp362 = tmp360 > tmp361
    tmp363 = tl.where(tmp362, tmp226, tmp22)
    tmp364 = (tmp199 / tmp363)
    tmp365 = tmp359 * tmp364
    tmp368 = (tmp246 / tmp363)
    tmp369 = tmp367 * tmp368
    tmp370 = tmp365 + tmp369
    tmp373 = (tmp266 / tmp363)
    tmp374 = tmp372 * tmp373
    tmp375 = tmp370 + tmp374
    tmp378 = (tmp226 / tmp363)
    tmp379 = tmp377 * tmp378
    tmp380 = tmp375 + tmp379
    tmp383 = tmp382 * tmp364
    tmp386 = tmp385 * tmp368
    tmp387 = tmp383 + tmp386
    tmp390 = tmp389 * tmp373
    tmp391 = tmp387 + tmp390
    tmp394 = tmp393 * tmp378
    tmp395 = tmp391 + tmp394
    tmp396 = tl_math.abs(tmp380)
    tmp397 = tmp396 > tmp361
    tmp398 = tl.where(tmp397, tmp380, tmp22)
    tmp399 = (tmp395 / tmp398)
    tmp402 = tmp401 * tmp364
    tmp405 = tmp404 * tmp368
    tmp406 = tmp402 + tmp405
    tmp409 = tmp408 * tmp373
    tmp410 = tmp406 + tmp409
    tmp413 = tmp412 * tmp378
    tmp414 = tmp410 + tmp413
    tmp415 = (tmp414 / tmp398)
    tmp418 = tmp417 * tmp364
    tmp421 = tmp420 * tmp368
    tmp422 = tmp418 + tmp421
    tmp425 = tmp424 * tmp373
    tmp426 = tmp422 + tmp425
    tmp429 = tmp428 * tmp378
    tmp430 = tmp426 + tmp429
    tmp431 = (tmp430 / tmp398)
    tmp432 = tl_math.abs(tmp231)
    tmp433 = tmp432 > tmp361
    tmp434 = tl.where(tmp433, tmp231, tmp22)
    tmp435 = (tmp211 / tmp434)
    tmp436 = tmp359 * tmp435
    tmp437 = (tmp251 / tmp434)
    tmp438 = tmp367 * tmp437
    tmp439 = tmp436 + tmp438
    tmp440 = (tmp271 / tmp434)
    tmp441 = tmp372 * tmp440
    tmp442 = tmp439 + tmp441
    tmp443 = (tmp231 / tmp434)
    tmp444 = tmp377 * tmp443
    tmp445 = tmp442 + tmp444
    tmp446 = tmp382 * tmp435
    tmp447 = tmp385 * tmp437
    tmp448 = tmp446 + tmp447
    tmp449 = tmp389 * tmp440
    tmp450 = tmp448 + tmp449
    tmp451 = tmp393 * tmp443
    tmp452 = tmp450 + tmp451
    tmp453 = tl_math.abs(tmp445)
    tmp454 = tmp453 > tmp361
    tmp455 = tl.where(tmp454, tmp445, tmp22)
    tmp456 = (tmp452 / tmp455)
    tmp457 = tmp401 * tmp435
    tmp458 = tmp404 * tmp437
    tmp459 = tmp457 + tmp458
    tmp460 = tmp408 * tmp440
    tmp461 = tmp459 + tmp460
    tmp462 = tmp412 * tmp443
    tmp463 = tmp461 + tmp462
    tmp464 = (tmp463 / tmp455)
    tmp465 = tmp417 * tmp435
    tmp466 = tmp420 * tmp437
    tmp467 = tmp465 + tmp466
    tmp468 = tmp424 * tmp440
    tmp469 = tmp467 + tmp468
    tmp470 = tmp428 * tmp443
    tmp471 = tmp469 + tmp470
    tmp472 = (tmp471 / tmp455)
    tmp475 = tmp473 - tmp474
    tmp476 = tmp475 * tmp475
    tmp479 = tmp477 - tmp478
    tmp480 = tmp479 * tmp479
    tmp481 = tmp476 + tmp480
    tmp484 = tmp482 - tmp483
    tmp485 = tmp484 * tmp484
    tmp486 = tmp481 + tmp485
    tmp487 = libdevice.sqrt(tmp486)
    tmp489 = tmp488 - tmp474
    tmp490 = tmp489 * tmp489
    tmp492 = tmp491 - tmp478
    tmp493 = tmp492 * tmp492
    tmp494 = tmp490 + tmp493
    tmp496 = tmp495 - tmp483
    tmp497 = tmp496 * tmp496
    tmp498 = tmp494 + tmp497
    tmp499 = libdevice.sqrt(tmp498)
    tmp500 = triton_helpers.maximum(tmp487, tmp499)
    tmp501 = tmp474.to(tl.float32)
    tmp502 = tmp501 - tmp299
    tmp503 = tmp502 * tmp502
    tmp504 = tmp478.to(tl.float32)
    tmp505 = tmp504 - tmp304
    tmp506 = tmp505 * tmp505
    tmp507 = tmp503 + tmp506
    tmp508 = tmp483.to(tl.float32)
    tmp509 = tmp508 - tmp310
    tmp510 = tmp509 * tmp509
    tmp511 = tmp507 + tmp510
    tmp512 = libdevice.sqrt(tmp511)
    tmp514 = triton_helpers.minimum(tmp513, tmp71)
    tmp515 = tmp514 + tmp73
    tmp516 = tmp514 < 0
    tmp517 = tl.where(tmp516, tmp515, tmp514)
    tl.device_assert(((0 <= tmp517) & (tmp517 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp517 < 1760")
    tmp520 = tmp519 + tmp79
    tmp521 = tmp519 < 0
    tmp522 = tl.where(tmp521, tmp520, tmp519)
    tl.device_assert(((0 <= tmp522) & (tmp522 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp522 < 1680")
    tmp524 = tl.load(in_ptr4 + (59136000 + tmp522 + 1680*tmp517), xmask, eviction_policy='evict_last')
    tmp525 = tmp524 == tmp524
    tmp526 = tl_math.abs(tmp524)
    tmp527 = tmp526 != tmp87
    tmp528 = tmp525 & tmp527
    tmp529 = tmp524 >= tmp90
    tmp530 = tmp528 & tmp529
    tmp531 = tmp524 < tmp93
    tmp532 = tmp530 & tmp531
    tmp534 = tmp533 == tmp533
    tmp535 = tl_math.abs(tmp533)
    tmp536 = tmp535 != tmp99
    tmp537 = tmp534 & tmp536
    tmp538 = tmp537 == 0
    tmp539 = tmp538.to(tl.int64)
    tmp540 = (tmp539 != 0)
    tmp542 = tmp541 == tmp541
    tmp543 = tl_math.abs(tmp541)
    tmp544 = tmp543 != tmp99
    tmp545 = tmp542 & tmp544
    tmp546 = tmp545 == 0
    tmp547 = tmp546.to(tl.int64)
    tmp548 = (tmp547 != 0)
    tmp549 = tmp540 | tmp548
    tmp551 = tmp550 == tmp550
    tmp552 = tl_math.abs(tmp550)
    tmp553 = tmp552 != tmp99
    tmp554 = tmp551 & tmp553
    tmp555 = tmp554 == 0
    tmp556 = tmp555.to(tl.int64)
    tmp557 = (tmp556 != 0)
    tmp558 = tmp549 | tmp557
    tmp559 = tmp558 == 0
    tmp560 = tmp532 & tmp559
    tmp561 = tl.load(in_ptr4 + (59136000 + tmp349 + 1680*tmp344), xmask, eviction_policy='evict_last')
    tmp562 = tmp561 == tmp561
    tmp563 = tl_math.abs(tmp561)
    tmp564 = tmp563 != tmp87
    tmp565 = tmp562 & tmp564
    tmp566 = tmp561 >= tmp90
    tmp567 = tmp565 & tmp566
    tmp568 = tmp561 < tmp93
    tmp569 = tmp567 & tmp568
    tmp570 = tmp474 == tmp474
    tmp571 = tl_math.abs(tmp474)
    tmp572 = tmp571 != tmp99
    tmp573 = tmp570 & tmp572
    tmp574 = tmp573 == 0
    tmp575 = tmp574.to(tl.int64)
    tmp576 = (tmp575 != 0)
    tmp577 = tmp478 == tmp478
    tmp578 = tl_math.abs(tmp478)
    tmp579 = tmp578 != tmp99
    tmp580 = tmp577 & tmp579
    tmp581 = tmp580 == 0
    tmp582 = tmp581.to(tl.int64)
    tmp583 = (tmp582 != 0)
    tmp584 = tmp576 | tmp583
    tmp585 = tmp483 == tmp483
    tmp586 = tl_math.abs(tmp483)
    tmp587 = tmp586 != tmp99
    tmp588 = tmp585 & tmp587
    tmp589 = tmp588 == 0
    tmp590 = tmp589.to(tl.int64)
    tmp591 = (tmp590 != 0)
    tmp592 = tmp584 | tmp591
    tmp593 = tmp592 == 0
    tmp594 = tmp569 & tmp593
    tmp596 = tmp595 - tmp533
    tmp597 = tmp596 * tmp596
    tmp599 = tmp598 - tmp541
    tmp600 = tmp599 * tmp599
    tmp601 = tmp597 + tmp600
    tmp603 = tmp602 - tmp550
    tmp604 = tmp603 * tmp603
    tmp605 = tmp601 + tmp604
    tmp606 = libdevice.sqrt(tmp605)
    tmp608 = tmp607 - tmp533
    tmp609 = tmp608 * tmp608
    tmp611 = tmp610 - tmp541
    tmp612 = tmp611 * tmp611
    tmp613 = tmp609 + tmp612
    tmp615 = tmp614 - tmp550
    tmp616 = tmp615 * tmp615
    tmp617 = tmp613 + tmp616
    tmp618 = libdevice.sqrt(tmp617)
    tmp619 = triton_helpers.maximum(tmp606, tmp618)
    tmp620 = tmp533.to(tl.float32)
    tmp621 = tmp620 - tmp299
    tmp622 = tmp621 * tmp621
    tmp623 = tmp541.to(tl.float32)
    tmp624 = tmp623 - tmp304
    tmp625 = tmp624 * tmp624
    tmp626 = tmp622 + tmp625
    tmp627 = tmp550.to(tl.float32)
    tmp628 = tmp627 - tmp310
    tmp629 = tmp628 * tmp628
    tmp630 = tmp626 + tmp629
    tmp631 = libdevice.sqrt(tmp630)
    tmp633 = tmp619 == tmp619
    tmp634 = tl_math.abs(tmp619)
    tmp635 = tmp634 != tmp99
    tmp636 = tmp633 & tmp635
    tmp637 = tmp560 & tmp636
    tmp638 = tmp619 > tmp321
    tmp639 = tmp637 & tmp638
    tmp640 = tmp632 & tmp639
    tmp641 = tl.load(in_ptr12 + (59136000 + 2*tmp522 + 3360*tmp517), xmask, eviction_policy='evict_last')
    tmp642 = tmp641 == tmp326
    tmp643 = tmp642 == 0
    tmp644 = tmp643.to(tl.int64)
    tmp645 = (tmp644 != 0)
    tmp646 = tl.load(in_ptr12 + (59136001 + 2*tmp522 + 3360*tmp517), xmask, eviction_policy='evict_last')
    tmp647 = tmp646 == tmp332
    tmp648 = tmp647 == 0
    tmp649 = tmp648.to(tl.int64)
    tmp650 = (tmp649 != 0)
    tmp651 = tmp645 | tmp650
    tmp652 = tmp651 == 0
    tmp653 = tmp640 & tmp652
    tmp655 = tmp500 == tmp500
    tmp656 = tl_math.abs(tmp500)
    tmp657 = tmp656 != tmp99
    tmp658 = tmp655 & tmp657
    tmp659 = tmp594 & tmp658
    tmp660 = tmp500 > tmp321
    tmp661 = tmp659 & tmp660
    tmp662 = tmp654 & tmp661
    tmp663 = tl.load(in_ptr12 + (59136000 + 2*tmp349 + 3360*tmp344), xmask, eviction_policy='evict_last')
    tmp664 = tmp663 == tmp326
    tmp665 = tmp664 == 0
    tmp666 = tmp665.to(tl.int64)
    tmp667 = (tmp666 != 0)
    tmp668 = tl.load(in_ptr12 + (59136001 + 2*tmp349 + 3360*tmp344), xmask, eviction_policy='evict_last')
    tmp669 = tmp668 == tmp332
    tmp670 = tmp669 == 0
    tmp671 = tmp670.to(tl.int64)
    tmp672 = (tmp671 != 0)
    tmp673 = tmp667 | tmp672
    tmp674 = tmp673 == 0
    tmp675 = tmp662 & tmp674
    tmp676 = tl.load(in_ptr25 + (59136000 + 3*tmp349 + 5040*tmp344), xmask, eviction_policy='evict_last')
    tmp677 = tmp676 * tmp676
    tmp678 = tl.load(in_ptr25 + (59136001 + 3*tmp349 + 5040*tmp344), xmask, eviction_policy='evict_last')
    tmp679 = tmp678 * tmp678
    tmp680 = tmp677 + tmp679
    tmp681 = tl.load(in_ptr25 + (59136002 + 3*tmp349 + 5040*tmp344), xmask, eviction_policy='evict_last')
    tmp682 = tmp681 * tmp681
    tmp683 = tmp680 + tmp682
    tmp684 = libdevice.sqrt(tmp683)
    tmp685 = tl.load(in_ptr25 + (59136000 + 3*tmp82 + 5040*tmp76), xmask, eviction_policy='evict_last')
    tmp686 = tmp685 * tmp685
    tmp687 = tl.load(in_ptr25 + (59136001 + 3*tmp82 + 5040*tmp76), xmask, eviction_policy='evict_last')
    tmp688 = tmp687 * tmp687
    tmp689 = tmp686 + tmp688
    tmp690 = tl.load(in_ptr25 + (59136002 + 3*tmp82 + 5040*tmp76), xmask, eviction_policy='evict_last')
    tmp691 = tmp690 * tmp690
    tmp692 = tmp689 + tmp691
    tmp693 = libdevice.sqrt(tmp692)
    tmp695 = triton_helpers.minimum(tmp694, tmp71)
    tmp696 = tmp695 + tmp73
    tmp697 = tmp695 < 0
    tmp698 = tl.where(tmp697, tmp696, tmp695)
    tl.device_assert(((0 <= tmp698) & (tmp698 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp698 < 1760")
    tmp701 = tmp700 + tmp79
    tmp702 = tmp700 < 0
    tmp703 = tl.where(tmp702, tmp701, tmp700)
    tl.device_assert(((0 <= tmp703) & (tmp703 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp703 < 1680")
    tmp705 = tl.load(in_ptr25 + (59136000 + 3*tmp703 + 5040*tmp698), xmask, eviction_policy='evict_last')
    tmp706 = tmp705 * tmp705
    tmp707 = tl.load(in_ptr25 + (59136001 + 3*tmp703 + 5040*tmp698), xmask, eviction_policy='evict_last')
    tmp708 = tmp707 * tmp707
    tmp709 = tmp706 + tmp708
    tmp710 = tl.load(in_ptr25 + (59136002 + 3*tmp703 + 5040*tmp698), xmask, eviction_policy='evict_last')
    tmp711 = tmp710 * tmp710
    tmp712 = tmp709 + tmp711
    tmp713 = libdevice.sqrt(tmp712)
    tmp714 = tl.load(in_ptr25 + (59136000 + 3*tmp522 + 5040*tmp517), xmask, eviction_policy='evict_last')
    tmp715 = tmp714 * tmp714
    tmp716 = tl.load(in_ptr25 + (59136001 + 3*tmp522 + 5040*tmp517), xmask, eviction_policy='evict_last')
    tmp717 = tmp716 * tmp716
    tmp718 = tmp715 + tmp717
    tmp719 = tl.load(in_ptr25 + (59136002 + 3*tmp522 + 5040*tmp517), xmask, eviction_policy='evict_last')
    tmp720 = tmp719 * tmp719
    tmp721 = tmp718 + tmp720
    tmp722 = libdevice.sqrt(tmp721)
    tmp723 = tl.load(in_ptr25 + (3*tmp133 + 5040*tmp128), xmask, eviction_policy='evict_last')
    tmp724 = tmp723 * tmp723
    tmp725 = tl.load(in_ptr25 + (1 + 3*tmp133 + 5040*tmp128), xmask, eviction_policy='evict_last')
    tmp726 = tmp725 * tmp725
    tmp727 = tmp724 + tmp726
    tmp728 = tl.load(in_ptr25 + (2 + 3*tmp133 + 5040*tmp128), xmask, eviction_policy='evict_last')
    tmp729 = tmp728 * tmp728
    tmp730 = tmp727 + tmp729
    tmp731 = libdevice.sqrt(tmp730)
    tmp732 = 1e-12
    tmp733 = triton_helpers.maximum(tmp731, tmp732)
    tmp734 = (tmp723 / tmp733)
    tmp735 = triton_helpers.maximum(tmp713, tmp732)
    tmp736 = (tmp705 / tmp735)
    tmp737 = tmp734 * tmp736
    tmp738 = (tmp725 / tmp733)
    tmp739 = (tmp707 / tmp735)
    tmp740 = tmp738 * tmp739
    tmp741 = tmp737 + tmp740
    tmp742 = (tmp728 / tmp733)
    tmp743 = (tmp710 / tmp735)
    tmp744 = tmp742 * tmp743
    tmp745 = tmp741 + tmp744
    tmp746 = triton_helpers.maximum(tmp722, tmp732)
    tmp747 = (tmp714 / tmp746)
    tmp748 = tmp734 * tmp747
    tmp749 = (tmp716 / tmp746)
    tmp750 = tmp738 * tmp749
    tmp751 = tmp748 + tmp750
    tmp752 = (tmp719 / tmp746)
    tmp753 = tmp742 * tmp752
    tmp754 = tmp751 + tmp753
    tmp755 = triton_helpers.maximum(tmp684, tmp732)
    tmp756 = (tmp676 / tmp755)
    tmp757 = tmp734 * tmp756
    tmp758 = (tmp678 / tmp755)
    tmp759 = tmp738 * tmp758
    tmp760 = tmp757 + tmp759
    tmp761 = (tmp681 / tmp755)
    tmp762 = tmp742 * tmp761
    tmp763 = tmp760 + tmp762
    tmp764 = triton_helpers.maximum(tmp693, tmp732)
    tmp765 = (tmp685 / tmp764)
    tmp766 = tmp734 * tmp765
    tmp767 = (tmp687 / tmp764)
    tmp768 = tmp738 * tmp767
    tmp769 = tmp766 + tmp768
    tmp770 = (tmp690 / tmp764)
    tmp771 = tmp742 * tmp770
    tmp772 = tmp769 + tmp771
    tmp774 = 1e-08
    tmp775 = tmp731 > tmp774
    tmp776 = tmp773 & tmp775
    tmp777 = tmp713 > tmp774
    tmp778 = tmp776 & tmp777
    tmp779 = 0.95
    tmp780 = tmp745 >= tmp779
    tmp781 = tmp778 & tmp780
    tmp783 = 0.1
    tmp784 = tmp782 <= tmp783
    tmp785 = tmp781 & tmp784
    tmp788 = tmp787.to(tl.float32)
    tmp789 = 1.5
    tmp790 = tmp788 * tmp789
    tmp791 = triton_helpers.maximum(tmp790, tmp774)
    tmp792 = tmp786 <= tmp791
    tmp793 = tmp785 & tmp792
    tmp794 = tmp745 - tmp779
    tmp795 = 20.0
    tmp796 = tmp794 * tmp795
    tmp797 = triton_helpers.maximum(tmp796, tmp90)
    tmp798 = triton_helpers.minimum(tmp797, tmp93)
    tmp799 = 10.0
    tmp800 = tmp782 * tmp799
    tmp801 = tmp93 - tmp800
    tmp802 = triton_helpers.maximum(tmp801, tmp90)
    tmp803 = triton_helpers.minimum(tmp802, tmp93)
    tmp804 = tmp798 * tmp803
    tmp805 = -tmp786
    tmp806 = (tmp805 / tmp791)
    tmp807 = tl_math.exp(tmp806)
    tmp808 = tmp804 * tmp807
    tmp809 = tl.where(tmp793, tmp808, tmp90)
    tmp810 = tmp653 & tmp775
    tmp811 = tmp722 > tmp774
    tmp812 = tmp810 & tmp811
    tmp813 = tmp754 >= tmp779
    tmp814 = tmp812 & tmp813
    tmp816 = tmp815 <= tmp783
    tmp817 = tmp814 & tmp816
    tmp818 = tmp631 <= tmp791
    tmp819 = tmp817 & tmp818
    tmp820 = tmp754 - tmp779
    tmp821 = tmp820 * tmp795
    tmp822 = triton_helpers.maximum(tmp821, tmp90)
    tmp823 = triton_helpers.minimum(tmp822, tmp93)
    tmp824 = tmp815 * tmp799
    tmp825 = tmp93 - tmp824
    tmp826 = triton_helpers.maximum(tmp825, tmp90)
    tmp827 = triton_helpers.minimum(tmp826, tmp93)
    tmp828 = tmp823 * tmp827
    tmp829 = -tmp631
    tmp830 = (tmp829 / tmp791)
    tmp831 = tl_math.exp(tmp830)
    tmp832 = tmp828 * tmp831
    tmp833 = tl.where(tmp819, tmp832, tmp90)
    tmp834 = tmp675 & tmp775
    tmp835 = tmp684 > tmp774
    tmp836 = tmp834 & tmp835
    tmp837 = tmp763 >= tmp779
    tmp838 = tmp836 & tmp837
    tmp839 = tmp354 <= tmp783
    tmp840 = tmp838 & tmp839
    tmp841 = tmp512 <= tmp791
    tmp842 = tmp840 & tmp841
    tmp843 = tmp763 - tmp779
    tmp844 = tmp843 * tmp795
    tmp845 = triton_helpers.maximum(tmp844, tmp90)
    tmp846 = triton_helpers.minimum(tmp845, tmp93)
    tmp847 = tmp354 * tmp799
    tmp848 = tmp93 - tmp847
    tmp849 = triton_helpers.maximum(tmp848, tmp90)
    tmp850 = triton_helpers.minimum(tmp849, tmp93)
    tmp851 = tmp846 * tmp850
    tmp852 = -tmp512
    tmp853 = (tmp852 / tmp791)
    tmp854 = tl_math.exp(tmp853)
    tmp855 = tmp851 * tmp854
    tmp856 = tl.where(tmp842, tmp855, tmp90)
    tmp857 = tmp339 & tmp775
    tmp858 = tmp693 > tmp774
    tmp859 = tmp857 & tmp858
    tmp860 = tmp772 >= tmp779
    tmp861 = tmp859 & tmp860
    tmp862 = tmp357 <= tmp783
    tmp863 = tmp861 & tmp862
    tmp864 = tmp314 <= tmp791
    tmp865 = tmp863 & tmp864
    tmp866 = tmp772 - tmp779
    tmp867 = tmp866 * tmp795
    tmp868 = triton_helpers.maximum(tmp867, tmp90)
    tmp869 = triton_helpers.minimum(tmp868, tmp93)
    tmp870 = tmp357 * tmp799
    tmp871 = tmp93 - tmp870
    tmp872 = triton_helpers.maximum(tmp871, tmp90)
    tmp873 = triton_helpers.minimum(tmp872, tmp93)
    tmp874 = tmp869 * tmp873
    tmp875 = -tmp314
    tmp876 = (tmp875 / tmp791)
    tmp877 = tl_math.exp(tmp876)
    tmp878 = tmp874 * tmp877
    tmp879 = tl.where(tmp865, tmp878, tmp90)
    tl.store(out_ptr0 + (x0), tmp24, xmask)
    tl.store(out_ptr1 + (x0), tmp39, xmask)
    tl.store(out_ptr2 + (x0), tmp54, xmask)
    tl.store(out_ptr3 + (x0), tmp69, xmask)
    tl.store(out_ptr5 + (x0), tmp168, xmask)
    tl.store(out_ptr19 + (x0), tmp399, xmask)
    tl.store(out_ptr20 + (x0), tmp415, xmask)
    tl.store(out_ptr21 + (x0), tmp431, xmask)
    tl.store(out_ptr23 + (x0), tmp456, xmask)
    tl.store(out_ptr24 + (x0), tmp464, xmask)
    tl.store(out_ptr25 + (x0), tmp472, xmask)
    tl.store(in_out_ptr3 + (x0), tmp809, xmask)
    tl.store(in_out_ptr4 + (x0), tmp833, xmask)
    tl.store(in_out_ptr5 + (x0), tmp856, xmask)
    tl.store(in_out_ptr6 + (x0), tmp879, xmask)

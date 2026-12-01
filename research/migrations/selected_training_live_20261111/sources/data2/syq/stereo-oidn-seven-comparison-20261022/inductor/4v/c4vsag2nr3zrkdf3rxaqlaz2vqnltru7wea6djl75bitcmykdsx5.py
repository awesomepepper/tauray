
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_out_ptr1': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*i64', 'in_ptr4': '*i64', 'in_ptr5': '*fp32', 'in_ptr6': '*fp64', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*i1', 'in_ptr10': '*i1', 'in_ptr11': '*fp64', 'in_ptr12': '*fp64', 'in_ptr13': '*i1', 'in_ptr14': '*i1', 'in_ptr15': '*fp64', 'in_ptr16': '*fp64', 'out_ptr0': '*fp64', 'out_ptr1': '*i1', 'out_ptr2': '*i1', 'out_ptr3': '*fp64', 'out_ptr4': '*fp32', 'out_ptr5': '*i64', 'out_ptr8': '*i64', 'out_ptr22': '*fp64', 'out_ptr23': '*fp64', 'out_ptr24': '*fp64', 'out_ptr26': '*fp64', 'out_ptr27': '*fp64', 'out_ptr28': '*fp64', 'out_ptr30': '*fp64', 'out_ptr31': '*fp64', 'out_ptr32': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=84, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]], (24,): [['tt.divisibility', 16]], (25,): [['tt.divisibility', 16]], (26,): [['tt.divisibility', 16]], (27,): [['tt.divisibility', 16]], (28,): [['tt.divisibility', 16]], (29,): [['tt.divisibility', 16]], (30,): [['tt.divisibility', 16]], (31,): [['tt.divisibility', 16]], (32,): [['tt.divisibility', 16]], (33,): [['tt.divisibility', 16]], (34,): [['tt.divisibility', 16]], (35,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_div_eq_floor_ge_gt_index_le_linalg_vector_norm_lt_maximum_mul_nan_to_num_ne_ones_like_rsub_scalar_tensor_sub_where_10', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 61, 'num_reduction': 0, 'backend_hash': '29F2B9B886C58616D2BB0E915E350E62F3834460A30F937A653E082AAE8DE289', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_div_eq_floor_ge_gt_index_le_linalg_vector_norm_lt_maximum_mul_nan_to_num_ne_ones_like_rsub_scalar_tensor_sub_where_10(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, in_ptr15, in_ptr16, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr8, out_ptr22, out_ptr23, out_ptr24, out_ptr26, out_ptr27, out_ptr28, out_ptr30, out_ptr31, out_ptr32, xnumel, XBLOCK : tl.constexpr):
    xnumel = 184800
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask)
    tmp4 = tl.load(in_ptr0 + (184800 + x0), xmask)
    tmp5 = tl.load(in_ptr1 + (184800 + x0), xmask)
    tmp9 = tl.load(in_ptr0 + (369600 + x0), xmask)
    tmp10 = tl.load(in_ptr1 + (369600 + x0), xmask)
    tmp15 = tl.load(in_ptr2 + (x0), xmask)
    tmp18 = tl.load(in_ptr2 + (184800 + x0), xmask)
    tmp22 = tl.load(in_ptr2 + (369600 + x0), xmask)
    tmp56 = tl.load(in_ptr3 + (x0), xmask)
    tmp64 = tl.load(in_ptr4 + (x0), xmask)
    tmp81 = tl.load(in_ptr6 + (x0), xmask)
    tmp90 = tl.load(in_ptr6 + (184800 + x0), xmask)
    tmp99 = tl.load(in_ptr6 + (369600 + x0), xmask)
    tmp110 = tl.load(in_ptr7 + (x0), xmask)
    tmp113 = tl.load(in_ptr7 + (184800 + x0), xmask)
    tmp117 = tl.load(in_ptr7 + (369600 + x0), xmask)
    tmp122 = tl.load(in_ptr8 + (x0), xmask)
    tmp125 = tl.load(in_ptr8 + (184800 + x0), xmask)
    tmp129 = tl.load(in_ptr8 + (369600 + x0), xmask)
    tmp147 = tl.load(in_ptr9 + (x0), xmask).to(tl.int1)
    tmp156 = tl.load(in_ptr10 + (x0), xmask).to(tl.int1)
    tmp157 = tl.load(in_ptr11 + (369600 + x0), xmask)
    tmp158 = tl.load(in_ptr12 + (x0), xmask)
    tmp172 = tl.load(in_out_ptr0 + (x0), xmask).to(tl.int1)
    tmp173 = tl.load(in_ptr13 + (x0), xmask).to(tl.int1)
    tmp175 = tl.load(in_ptr14 + (x0), xmask).to(tl.int1)
    tmp178 = tl.load(in_ptr11 + (x0), xmask)
    tmp207 = tl.load(in_ptr11 + (184800 + x0), xmask)
    tmp231 = tl.load(in_ptr15 + (0))
    tmp232 = tl.broadcast_to(tmp231, [XBLOCK])
    tmp241 = tl.load(in_ptr15 + (1))
    tmp242 = tl.broadcast_to(tmp241, [XBLOCK])
    tmp252 = tl.load(in_ptr15 + (2))
    tmp253 = tl.broadcast_to(tmp252, [XBLOCK])
    tmp266 = tl.load(in_ptr15 + (3))
    tmp267 = tl.broadcast_to(tmp266, [XBLOCK])
    tmp286 = tl.load(in_ptr15 + (12))
    tmp287 = tl.broadcast_to(tmp286, [XBLOCK])
    tmp289 = tl.load(in_ptr15 + (13))
    tmp290 = tl.broadcast_to(tmp289, [XBLOCK])
    tmp293 = tl.load(in_ptr15 + (14))
    tmp294 = tl.broadcast_to(tmp293, [XBLOCK])
    tmp297 = tl.load(in_ptr15 + (15))
    tmp298 = tl.broadcast_to(tmp297, [XBLOCK])
    tmp309 = tl.load(in_ptr15 + (4))
    tmp310 = tl.broadcast_to(tmp309, [XBLOCK])
    tmp312 = tl.load(in_ptr15 + (5))
    tmp313 = tl.broadcast_to(tmp312, [XBLOCK])
    tmp316 = tl.load(in_ptr15 + (6))
    tmp317 = tl.broadcast_to(tmp316, [XBLOCK])
    tmp320 = tl.load(in_ptr15 + (7))
    tmp321 = tl.broadcast_to(tmp320, [XBLOCK])
    tmp332 = tl.load(in_ptr15 + (8))
    tmp333 = tl.broadcast_to(tmp332, [XBLOCK])
    tmp335 = tl.load(in_ptr15 + (9))
    tmp336 = tl.broadcast_to(tmp335, [XBLOCK])
    tmp339 = tl.load(in_ptr15 + (10))
    tmp340 = tl.broadcast_to(tmp339, [XBLOCK])
    tmp343 = tl.load(in_ptr15 + (11))
    tmp344 = tl.broadcast_to(tmp343, [XBLOCK])
    tmp355 = tl.load(in_ptr16 + (12))
    tmp356 = tl.broadcast_to(tmp355, [XBLOCK])
    tmp362 = tl.load(in_ptr16 + (13))
    tmp363 = tl.broadcast_to(tmp362, [XBLOCK])
    tmp367 = tl.load(in_ptr16 + (14))
    tmp368 = tl.broadcast_to(tmp367, [XBLOCK])
    tmp372 = tl.load(in_ptr16 + (15))
    tmp373 = tl.broadcast_to(tmp372, [XBLOCK])
    tmp377 = tl.load(in_ptr16 + (0))
    tmp378 = tl.broadcast_to(tmp377, [XBLOCK])
    tmp380 = tl.load(in_ptr16 + (1))
    tmp381 = tl.broadcast_to(tmp380, [XBLOCK])
    tmp384 = tl.load(in_ptr16 + (2))
    tmp385 = tl.broadcast_to(tmp384, [XBLOCK])
    tmp388 = tl.load(in_ptr16 + (3))
    tmp389 = tl.broadcast_to(tmp388, [XBLOCK])
    tmp396 = tl.load(in_ptr16 + (4))
    tmp397 = tl.broadcast_to(tmp396, [XBLOCK])
    tmp399 = tl.load(in_ptr16 + (5))
    tmp400 = tl.broadcast_to(tmp399, [XBLOCK])
    tmp403 = tl.load(in_ptr16 + (6))
    tmp404 = tl.broadcast_to(tmp403, [XBLOCK])
    tmp407 = tl.load(in_ptr16 + (7))
    tmp408 = tl.broadcast_to(tmp407, [XBLOCK])
    tmp412 = tl.load(in_ptr16 + (8))
    tmp413 = tl.broadcast_to(tmp412, [XBLOCK])
    tmp415 = tl.load(in_ptr16 + (9))
    tmp416 = tl.broadcast_to(tmp415, [XBLOCK])
    tmp419 = tl.load(in_ptr16 + (10))
    tmp420 = tl.broadcast_to(tmp419, [XBLOCK])
    tmp423 = tl.load(in_ptr16 + (11))
    tmp424 = tl.broadcast_to(tmp423, [XBLOCK])
    tmp2 = tmp0 - tmp1
    tmp3 = tmp2 * tmp2
    tmp6 = tmp4 - tmp5
    tmp7 = tmp6 * tmp6
    tmp8 = tmp3 + tmp7
    tmp11 = tmp9 - tmp10
    tmp12 = tmp11 * tmp11
    tmp13 = tmp8 + tmp12
    tmp14 = libdevice.sqrt(tmp13)
    tmp16 = tmp15 - tmp1
    tmp17 = tmp16 * tmp16
    tmp19 = tmp18 - tmp5
    tmp20 = tmp19 * tmp19
    tmp21 = tmp17 + tmp20
    tmp23 = tmp22 - tmp10
    tmp24 = tmp23 * tmp23
    tmp25 = tmp21 + tmp24
    tmp26 = libdevice.sqrt(tmp25)
    tmp27 = triton_helpers.maximum(tmp14, tmp26)
    tmp28 = tmp1.to(tl.float32)
    tmp29 = tmp28 == tmp28
    tmp30 = tl_math.abs(tmp28)
    tmp31 = float("inf")
    tmp32 = tmp30 != tmp31
    tmp33 = tmp29 & tmp32
    tmp34 = tmp33 == 0
    tmp35 = tmp34.to(tl.int64)
    tmp36 = (tmp35 != 0)
    tmp37 = tmp5.to(tl.float32)
    tmp38 = tmp37 == tmp37
    tmp39 = tl_math.abs(tmp37)
    tmp40 = tmp39 != tmp31
    tmp41 = tmp38 & tmp40
    tmp42 = tmp41 == 0
    tmp43 = tmp42.to(tl.int64)
    tmp44 = (tmp43 != 0)
    tmp45 = tmp36 | tmp44
    tmp46 = tmp10.to(tl.float32)
    tmp47 = tmp46 == tmp46
    tmp48 = tl_math.abs(tmp46)
    tmp49 = tmp48 != tmp31
    tmp50 = tmp47 & tmp49
    tmp51 = tmp50 == 0
    tmp52 = tmp51.to(tl.int64)
    tmp53 = (tmp52 != 0)
    tmp54 = tmp45 | tmp53
    tmp55 = tmp54 == 0
    tmp57 = tl.full([1], 1759, tl.int64)
    tmp58 = triton_helpers.minimum(tmp56, tmp57)
    tmp59 = tl.full([XBLOCK], 1760, tl.int32)
    tmp60 = tmp58 + tmp59
    tmp61 = tmp58 < 0
    tmp62 = tl.where(tmp61, tmp60, tmp58)
    tl.device_assert(((0 <= tmp62) & (tmp62 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp62 < 1760")
    tmp65 = tl.full([XBLOCK], 1680, tl.int32)
    tmp66 = tmp64 + tmp65
    tmp67 = tmp64 < 0
    tmp68 = tl.where(tmp67, tmp66, tmp64)
    tl.device_assert(((0 <= tmp68) & (tmp68 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp68 < 1680")
    tmp70 = tl.load(in_ptr5 + (tmp68 + 1680*tmp62), xmask, eviction_policy='evict_last')
    tmp71 = tmp70 == tmp70
    tmp72 = tl_math.abs(tmp70)
    tmp73 = tmp72 != tmp31
    tmp74 = tmp71 & tmp73
    tmp75 = 0.0
    tmp76 = tmp70 >= tmp75
    tmp77 = tmp74 & tmp76
    tmp78 = 1.0
    tmp79 = tmp70 < tmp78
    tmp80 = tmp77 & tmp79
    tmp82 = tmp81 == tmp81
    tmp83 = tl_math.abs(tmp81)
    tmp84 = tl.full([1], float("inf"), tl.float64)
    tmp85 = tmp83 != tmp84
    tmp86 = tmp82 & tmp85
    tmp87 = tmp86 == 0
    tmp88 = tmp87.to(tl.int64)
    tmp89 = (tmp88 != 0)
    tmp91 = tmp90 == tmp90
    tmp92 = tl_math.abs(tmp90)
    tmp93 = tmp92 != tmp84
    tmp94 = tmp91 & tmp93
    tmp95 = tmp94 == 0
    tmp96 = tmp95.to(tl.int64)
    tmp97 = (tmp96 != 0)
    tmp98 = tmp89 | tmp97
    tmp100 = tmp99 == tmp99
    tmp101 = tl_math.abs(tmp99)
    tmp102 = tmp101 != tmp84
    tmp103 = tmp100 & tmp102
    tmp104 = tmp103 == 0
    tmp105 = tmp104.to(tl.int64)
    tmp106 = (tmp105 != 0)
    tmp107 = tmp98 | tmp106
    tmp108 = tmp107 == 0
    tmp109 = tmp80 & tmp108
    tmp111 = tmp110 - tmp81
    tmp112 = tmp111 * tmp111
    tmp114 = tmp113 - tmp90
    tmp115 = tmp114 * tmp114
    tmp116 = tmp112 + tmp115
    tmp118 = tmp117 - tmp99
    tmp119 = tmp118 * tmp118
    tmp120 = tmp116 + tmp119
    tmp121 = libdevice.sqrt(tmp120)
    tmp123 = tmp122 - tmp81
    tmp124 = tmp123 * tmp123
    tmp126 = tmp125 - tmp90
    tmp127 = tmp126 * tmp126
    tmp128 = tmp124 + tmp127
    tmp130 = tmp129 - tmp99
    tmp131 = tmp130 * tmp130
    tmp132 = tmp128 + tmp131
    tmp133 = libdevice.sqrt(tmp132)
    tmp134 = triton_helpers.maximum(tmp121, tmp133)
    tmp135 = tmp81.to(tl.float32)
    tmp136 = tmp135 - tmp28
    tmp137 = tmp136 * tmp136
    tmp138 = tmp90.to(tl.float32)
    tmp139 = tmp138 - tmp37
    tmp140 = tmp139 * tmp139
    tmp141 = tmp137 + tmp140
    tmp142 = tmp99.to(tl.float32)
    tmp143 = tmp142 - tmp46
    tmp144 = tmp143 * tmp143
    tmp145 = tmp141 + tmp144
    tmp146 = libdevice.sqrt(tmp145)
    tmp148 = tmp27 == tmp27
    tmp149 = tl_math.abs(tmp27)
    tmp150 = tmp149 != tmp84
    tmp151 = tmp148 & tmp150
    tmp152 = tmp147 & tmp151
    tmp153 = tl.full([1], 1e-10, tl.float64)
    tmp154 = tmp27 > tmp153
    tmp155 = tmp152 & tmp154
    tmp159 = tl_math.abs(tmp158)
    tmp160 = tl.full([1], 1e-12, tl.float64)
    tmp161 = tmp159 > tmp160
    tmp162 = tl.full([1], 1.0, tl.float64)
    tmp163 = tl.where(tmp161, tmp158, tmp162)
    tmp164 = (tmp157 / tmp163)
    tmp165 = tl.full([1], 0.0, tl.float64)
    tmp166 = tmp164 >= tmp165
    tmp167 = tmp156 & tmp166
    tmp168 = tmp164 <= tmp162
    tmp169 = tmp167 & tmp168
    tmp170 = tmp169 & tmp55
    tmp171 = tmp155 & tmp170
    tmp174 = tmp172 & tmp173
    tmp176 = tmp174 & tmp175
    tmp177 = tmp171 & tmp176
    tmp179 = (tmp178 / tmp163)
    tmp180 = tl.full([1], 0.5, tl.float64)
    tmp181 = tmp179 * tmp180
    tmp182 = tmp181 + tmp180
    tmp183 = tl.full([1], 1680.0, tl.float64)
    tmp184 = tmp182 * tmp183
    tmp185 = tmp184 == tmp84
    tmp186 = tl.full([1], float("-inf"), tl.float64)
    tmp187 = tmp184 == tmp186
    tmp188 = libdevice.isnan(tmp184).to(tl.int1)
    tmp189 = tl.full([1], -1000000000.0, tl.float64)
    tmp190 = tl.where(tmp188, tmp189, tmp184)
    tmp191 = tl.where(tmp187, tmp189, tmp190)
    tmp192 = tl.full([1], 1000000000.0, tl.float64)
    tmp193 = tl.where(tmp185, tmp192, tmp191)
    tmp194 = tmp193 - tmp180
    tmp195 = libdevice.floor(tmp194)
    tmp196 = tmp195.to(tl.int64)
    tmp197 = tl.full([1], 1, tl.int64)
    tmp198 = tmp196 + tmp197
    tmp199 = tl.full([1], 0, tl.int64)
    tmp200 = tmp198 >= tmp199
    tmp201 = tl.full([1], 1680, tl.int64)
    tmp202 = tmp198 < tmp201
    tmp203 = tmp200 & tmp202
    tmp204 = triton_helpers.maximum(tmp198, tmp199)
    tmp205 = tl.full([1], 1679, tl.int64)
    tmp206 = triton_helpers.minimum(tmp204, tmp205)
    tmp208 = (tmp207 / tmp163)
    tmp209 = tmp208 * tmp180
    tmp210 = tmp209 + tmp180
    tmp211 = tmp162 - tmp210
    tmp212 = tl.full([1], 1760.0, tl.float64)
    tmp213 = tmp211 * tmp212
    tmp214 = tmp213 == tmp84
    tmp215 = tmp213 == tmp186
    tmp216 = libdevice.isnan(tmp213).to(tl.int1)
    tmp217 = tl.where(tmp216, tmp189, tmp213)
    tmp218 = tl.where(tmp215, tmp189, tmp217)
    tmp219 = tl.where(tmp214, tmp192, tmp218)
    tmp220 = tmp219 - tmp180
    tmp221 = libdevice.floor(tmp220)
    tmp222 = tmp221.to(tl.int64)
    tmp223 = tmp222 + tmp197
    tmp224 = tmp223 >= tmp199
    tmp225 = tl.full([1], 1760, tl.int64)
    tmp226 = tmp223 < tmp225
    tmp227 = triton_helpers.maximum(tmp223, tmp199)
    tmp228 = tmp203 & tmp224
    tmp229 = tmp228 & tmp226
    tmp230 = tmp171 & tmp229
    tmp233 = tmp206.to(tl.float64)
    tmp234 = tmp233 + tmp180
    tmp235 = tl.full([1], 0.0005952380952380953, tl.float64)
    tmp236 = tmp234 * tmp235
    tmp237 = tl.full([1], 2.0, tl.float64)
    tmp238 = tmp236 * tmp237
    tmp239 = tmp238 - tmp162
    tmp240 = tmp232 * tmp239
    tmp243 = triton_helpers.minimum(tmp227, tmp57)
    tmp244 = tmp243.to(tl.float64)
    tmp245 = tmp244 + tmp180
    tmp246 = tl.full([1], 0.0005681818181818182, tl.float64)
    tmp247 = tmp245 * tmp246
    tmp248 = tmp247 * tmp237
    tmp249 = tmp162 - tmp248
    tmp250 = tmp242 * tmp249
    tmp251 = tmp240 + tmp250
    tmp254 = tmp243 + tmp59
    tmp255 = tmp243 < 0
    tmp256 = tl.where(tmp255, tmp254, tmp243)
    tl.device_assert(((0 <= tmp256) & (tmp256 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp256 < 1760")
    tmp258 = tmp206 + tmp65
    tmp259 = tmp206 < 0
    tmp260 = tl.where(tmp259, tmp258, tmp206)
    tl.device_assert(((0 <= tmp260) & (tmp260 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp260 < 1680")
    tmp262 = tl.load(in_ptr5 + (tmp260 + 1680*tmp256), xmask, eviction_policy='evict_last')
    tmp263 = tmp262.to(tl.float64)
    tmp264 = tmp253 * tmp263
    tmp265 = tmp251 + tmp264
    tmp268 = tmp267 * tmp162
    tmp269 = tmp265 + tmp268
    tmp270 = tmp234 + tmp162
    tmp271 = tmp270 * tmp235
    tmp272 = tmp271 * tmp237
    tmp273 = tmp272 - tmp162
    tmp274 = tmp232 * tmp273
    tmp275 = tmp274 + tmp250
    tmp276 = tmp275 + tmp264
    tmp277 = tmp276 + tmp268
    tmp278 = tmp245 + tmp162
    tmp279 = tmp278 * tmp246
    tmp280 = tmp279 * tmp237
    tmp281 = tmp162 - tmp280
    tmp282 = tmp242 * tmp281
    tmp283 = tmp240 + tmp282
    tmp284 = tmp283 + tmp264
    tmp285 = tmp284 + tmp268
    tmp288 = tmp287 * tmp239
    tmp291 = tmp290 * tmp249
    tmp292 = tmp288 + tmp291
    tmp295 = tmp294 * tmp263
    tmp296 = tmp292 + tmp295
    tmp299 = tmp298 * tmp162
    tmp300 = tmp296 + tmp299
    tmp301 = tmp287 * tmp273
    tmp302 = tmp301 + tmp291
    tmp303 = tmp302 + tmp295
    tmp304 = tmp303 + tmp299
    tmp305 = tmp290 * tmp281
    tmp306 = tmp288 + tmp305
    tmp307 = tmp306 + tmp295
    tmp308 = tmp307 + tmp299
    tmp311 = tmp310 * tmp239
    tmp314 = tmp313 * tmp249
    tmp315 = tmp311 + tmp314
    tmp318 = tmp317 * tmp263
    tmp319 = tmp315 + tmp318
    tmp322 = tmp321 * tmp162
    tmp323 = tmp319 + tmp322
    tmp324 = tmp310 * tmp273
    tmp325 = tmp324 + tmp314
    tmp326 = tmp325 + tmp318
    tmp327 = tmp326 + tmp322
    tmp328 = tmp313 * tmp281
    tmp329 = tmp311 + tmp328
    tmp330 = tmp329 + tmp318
    tmp331 = tmp330 + tmp322
    tmp334 = tmp333 * tmp239
    tmp337 = tmp336 * tmp249
    tmp338 = tmp334 + tmp337
    tmp341 = tmp340 * tmp263
    tmp342 = tmp338 + tmp341
    tmp345 = tmp344 * tmp162
    tmp346 = tmp342 + tmp345
    tmp347 = tmp333 * tmp273
    tmp348 = tmp347 + tmp337
    tmp349 = tmp348 + tmp341
    tmp350 = tmp349 + tmp345
    tmp351 = tmp336 * tmp281
    tmp352 = tmp334 + tmp351
    tmp353 = tmp352 + tmp341
    tmp354 = tmp353 + tmp345
    tmp357 = tl_math.abs(tmp300)
    tmp358 = tmp357 > tmp160
    tmp359 = tl.where(tmp358, tmp300, tmp162)
    tmp360 = (tmp269 / tmp359)
    tmp361 = tmp356 * tmp360
    tmp364 = (tmp323 / tmp359)
    tmp365 = tmp363 * tmp364
    tmp366 = tmp361 + tmp365
    tmp369 = (tmp346 / tmp359)
    tmp370 = tmp368 * tmp369
    tmp371 = tmp366 + tmp370
    tmp374 = (tmp300 / tmp359)
    tmp375 = tmp373 * tmp374
    tmp376 = tmp371 + tmp375
    tmp379 = tmp378 * tmp360
    tmp382 = tmp381 * tmp364
    tmp383 = tmp379 + tmp382
    tmp386 = tmp385 * tmp369
    tmp387 = tmp383 + tmp386
    tmp390 = tmp389 * tmp374
    tmp391 = tmp387 + tmp390
    tmp392 = tl_math.abs(tmp376)
    tmp393 = tmp392 > tmp160
    tmp394 = tl.where(tmp393, tmp376, tmp162)
    tmp395 = (tmp391 / tmp394)
    tmp398 = tmp397 * tmp360
    tmp401 = tmp400 * tmp364
    tmp402 = tmp398 + tmp401
    tmp405 = tmp404 * tmp369
    tmp406 = tmp402 + tmp405
    tmp409 = tmp408 * tmp374
    tmp410 = tmp406 + tmp409
    tmp411 = (tmp410 / tmp394)
    tmp414 = tmp413 * tmp360
    tmp417 = tmp416 * tmp364
    tmp418 = tmp414 + tmp417
    tmp421 = tmp420 * tmp369
    tmp422 = tmp418 + tmp421
    tmp425 = tmp424 * tmp374
    tmp426 = tmp422 + tmp425
    tmp427 = (tmp426 / tmp394)
    tmp428 = tl_math.abs(tmp304)
    tmp429 = tmp428 > tmp160
    tmp430 = tl.where(tmp429, tmp304, tmp162)
    tmp431 = (tmp277 / tmp430)
    tmp432 = tmp356 * tmp431
    tmp433 = (tmp327 / tmp430)
    tmp434 = tmp363 * tmp433
    tmp435 = tmp432 + tmp434
    tmp436 = (tmp350 / tmp430)
    tmp437 = tmp368 * tmp436
    tmp438 = tmp435 + tmp437
    tmp439 = (tmp304 / tmp430)
    tmp440 = tmp373 * tmp439
    tmp441 = tmp438 + tmp440
    tmp442 = tmp378 * tmp431
    tmp443 = tmp381 * tmp433
    tmp444 = tmp442 + tmp443
    tmp445 = tmp385 * tmp436
    tmp446 = tmp444 + tmp445
    tmp447 = tmp389 * tmp439
    tmp448 = tmp446 + tmp447
    tmp449 = tl_math.abs(tmp441)
    tmp450 = tmp449 > tmp160
    tmp451 = tl.where(tmp450, tmp441, tmp162)
    tmp452 = (tmp448 / tmp451)
    tmp453 = tmp397 * tmp431
    tmp454 = tmp400 * tmp433
    tmp455 = tmp453 + tmp454
    tmp456 = tmp404 * tmp436
    tmp457 = tmp455 + tmp456
    tmp458 = tmp408 * tmp439
    tmp459 = tmp457 + tmp458
    tmp460 = (tmp459 / tmp451)
    tmp461 = tmp413 * tmp431
    tmp462 = tmp416 * tmp433
    tmp463 = tmp461 + tmp462
    tmp464 = tmp420 * tmp436
    tmp465 = tmp463 + tmp464
    tmp466 = tmp424 * tmp439
    tmp467 = tmp465 + tmp466
    tmp468 = (tmp467 / tmp451)
    tmp469 = tl_math.abs(tmp308)
    tmp470 = tmp469 > tmp160
    tmp471 = tl.where(tmp470, tmp308, tmp162)
    tmp472 = (tmp285 / tmp471)
    tmp473 = tmp356 * tmp472
    tmp474 = (tmp331 / tmp471)
    tmp475 = tmp363 * tmp474
    tmp476 = tmp473 + tmp475
    tmp477 = (tmp354 / tmp471)
    tmp478 = tmp368 * tmp477
    tmp479 = tmp476 + tmp478
    tmp480 = (tmp308 / tmp471)
    tmp481 = tmp373 * tmp480
    tmp482 = tmp479 + tmp481
    tmp483 = tmp378 * tmp472
    tmp484 = tmp381 * tmp474
    tmp485 = tmp483 + tmp484
    tmp486 = tmp385 * tmp477
    tmp487 = tmp485 + tmp486
    tmp488 = tmp389 * tmp480
    tmp489 = tmp487 + tmp488
    tmp490 = tl_math.abs(tmp482)
    tmp491 = tmp490 > tmp160
    tmp492 = tl.where(tmp491, tmp482, tmp162)
    tmp493 = (tmp489 / tmp492)
    tmp494 = tmp397 * tmp472
    tmp495 = tmp400 * tmp474
    tmp496 = tmp494 + tmp495
    tmp497 = tmp404 * tmp477
    tmp498 = tmp496 + tmp497
    tmp499 = tmp408 * tmp480
    tmp500 = tmp498 + tmp499
    tmp501 = (tmp500 / tmp492)
    tmp502 = tmp413 * tmp472
    tmp503 = tmp416 * tmp474
    tmp504 = tmp502 + tmp503
    tmp505 = tmp420 * tmp477
    tmp506 = tmp504 + tmp505
    tmp507 = tmp424 * tmp480
    tmp508 = tmp506 + tmp507
    tmp509 = (tmp508 / tmp492)
    tl.store(out_ptr0 + (x0), tmp27, xmask)
    tl.store(out_ptr1 + (x0), tmp55, xmask)
    tl.store(out_ptr2 + (x0), tmp109, xmask)
    tl.store(out_ptr3 + (x0), tmp134, xmask)
    tl.store(out_ptr4 + (x0), tmp146, xmask)
    tl.store(in_out_ptr0 + (x0), tmp177, xmask)
    tl.store(out_ptr5 + (x0), tmp206, xmask)
    tl.store(out_ptr8 + (x0), tmp227, xmask)
    tl.store(in_out_ptr1 + (x0), tmp230, xmask)
    tl.store(out_ptr22 + (x0), tmp395, xmask)
    tl.store(out_ptr23 + (x0), tmp411, xmask)
    tl.store(out_ptr24 + (x0), tmp427, xmask)
    tl.store(out_ptr26 + (x0), tmp452, xmask)
    tl.store(out_ptr27 + (x0), tmp460, xmask)
    tl.store(out_ptr28 + (x0), tmp468, xmask)
    tl.store(out_ptr30 + (x0), tmp493, xmask)
    tl.store(out_ptr31 + (x0), tmp501, xmask)
    tl.store(out_ptr32 + (x0), tmp509, xmask)

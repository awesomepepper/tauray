
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_out_ptr1': '*i1', 'in_out_ptr2': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*i1', 'in_ptr3': '*fp64', 'in_ptr4': '*i1', 'in_ptr5': '*i1', 'in_ptr6': '*fp64', 'in_ptr7': '*fp32', 'in_ptr8': '*fp64', 'in_ptr9': '*i1', 'in_ptr10': '*fp64', 'in_ptr11': '*i64', 'in_ptr12': '*i64', 'in_ptr13': '*i32', 'in_ptr14': '*i64', 'in_ptr15': '*i64', 'in_ptr16': '*fp32', 'out_ptr0': '*i64', 'out_ptr1': '*i64', 'out_ptr4': '*i64', 'out_ptr7': '*i64', 'out_ptr33': '*fp64', 'out_ptr34': '*fp64', 'out_ptr35': '*fp64', 'out_ptr37': '*fp64', 'out_ptr38': '*fp64', 'out_ptr39': '*fp64', 'out_ptr41': '*fp64', 'out_ptr42': '*fp64', 'out_ptr43': '*fp64', 'out_ptr45': '*fp64', 'out_ptr46': '*fp64', 'out_ptr47': '*fp64', 'out_ptr49': '*fp64', 'out_ptr50': '*fp64', 'out_ptr51': '*fp64', 'out_ptr53': '*fp64', 'out_ptr54': '*fp64', 'out_ptr55': '*fp64', 'out_ptr56': '*fp32', 'out_ptr57': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=84, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]], (24,): [['tt.divisibility', 16]], (25,): [['tt.divisibility', 16]], (26,): [['tt.divisibility', 16]], (27,): [['tt.divisibility', 16]], (28,): [['tt.divisibility', 16]], (29,): [['tt.divisibility', 16]], (30,): [['tt.divisibility', 16]], (31,): [['tt.divisibility', 16]], (32,): [['tt.divisibility', 16]], (33,): [['tt.divisibility', 16]], (34,): [['tt.divisibility', 16]], (35,): [['tt.divisibility', 16]], (36,): [['tt.divisibility', 16]], (37,): [['tt.divisibility', 16]], (38,): [['tt.divisibility', 16]], (39,): [['tt.divisibility', 16]], (40,): [['tt.divisibility', 16]], (41,): [['tt.divisibility', 16]], (42,): [['tt.divisibility', 16]], (43,): [['tt.divisibility', 16]], (44,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_div_eq_floor_ge_gt_index_le_lt_mul_nan_to_num_ne_ones_like_rsub_scalar_tensor_sub_where_11', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2'], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 47, 'num_reduction': 0, 'backend_hash': '29F2B9B886C58616D2BB0E915E350E62F3834460A30F937A653E082AAE8DE289', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_div_eq_floor_ge_gt_index_le_lt_mul_nan_to_num_ne_ones_like_rsub_scalar_tensor_sub_where_11(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, in_ptr15, in_ptr16, out_ptr0, out_ptr1, out_ptr4, out_ptr7, out_ptr33, out_ptr34, out_ptr35, out_ptr37, out_ptr38, out_ptr39, out_ptr41, out_ptr42, out_ptr43, out_ptr45, out_ptr46, out_ptr47, out_ptr49, out_ptr50, out_ptr51, out_ptr53, out_ptr54, out_ptr55, out_ptr56, out_ptr57, xnumel, XBLOCK : tl.constexpr):
    xnumel = 184800
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask)
    tmp42 = tl.load(in_ptr0 + (184800 + x0), xmask)
    tmp67 = tl.load(in_ptr2 + (x0), xmask).to(tl.int1)
    tmp68 = tl.load(in_ptr3 + (x0), xmask)
    tmp77 = tl.load(in_ptr4 + (x0), xmask).to(tl.int1)
    tmp78 = tl.load(in_ptr0 + (369600 + x0), xmask)
    tmp85 = tl.load(in_ptr5 + (x0), xmask).to(tl.int1)
    tmp94 = tl.load(in_ptr6 + (0))
    tmp95 = tl.broadcast_to(tmp94, [XBLOCK])
    tmp104 = tl.load(in_ptr6 + (1))
    tmp105 = tl.broadcast_to(tmp104, [XBLOCK])
    tmp116 = tl.load(in_ptr6 + (2))
    tmp117 = tl.broadcast_to(tmp116, [XBLOCK])
    tmp132 = tl.load(in_ptr6 + (3))
    tmp133 = tl.broadcast_to(tmp132, [XBLOCK])
    tmp152 = tl.load(in_ptr6 + (12))
    tmp153 = tl.broadcast_to(tmp152, [XBLOCK])
    tmp155 = tl.load(in_ptr6 + (13))
    tmp156 = tl.broadcast_to(tmp155, [XBLOCK])
    tmp159 = tl.load(in_ptr6 + (14))
    tmp160 = tl.broadcast_to(tmp159, [XBLOCK])
    tmp163 = tl.load(in_ptr6 + (15))
    tmp164 = tl.broadcast_to(tmp163, [XBLOCK])
    tmp175 = tl.load(in_ptr6 + (4))
    tmp176 = tl.broadcast_to(tmp175, [XBLOCK])
    tmp178 = tl.load(in_ptr6 + (5))
    tmp179 = tl.broadcast_to(tmp178, [XBLOCK])
    tmp182 = tl.load(in_ptr6 + (6))
    tmp183 = tl.broadcast_to(tmp182, [XBLOCK])
    tmp186 = tl.load(in_ptr6 + (7))
    tmp187 = tl.broadcast_to(tmp186, [XBLOCK])
    tmp198 = tl.load(in_ptr6 + (8))
    tmp199 = tl.broadcast_to(tmp198, [XBLOCK])
    tmp201 = tl.load(in_ptr6 + (9))
    tmp202 = tl.broadcast_to(tmp201, [XBLOCK])
    tmp205 = tl.load(in_ptr6 + (10))
    tmp206 = tl.broadcast_to(tmp205, [XBLOCK])
    tmp209 = tl.load(in_ptr6 + (11))
    tmp210 = tl.broadcast_to(tmp209, [XBLOCK])
    tmp306 = tl.load(in_ptr8 + (12))
    tmp307 = tl.broadcast_to(tmp306, [XBLOCK])
    tmp313 = tl.load(in_ptr8 + (13))
    tmp314 = tl.broadcast_to(tmp313, [XBLOCK])
    tmp318 = tl.load(in_ptr8 + (14))
    tmp319 = tl.broadcast_to(tmp318, [XBLOCK])
    tmp323 = tl.load(in_ptr8 + (15))
    tmp324 = tl.broadcast_to(tmp323, [XBLOCK])
    tmp328 = tl.load(in_ptr8 + (0))
    tmp329 = tl.broadcast_to(tmp328, [XBLOCK])
    tmp331 = tl.load(in_ptr8 + (1))
    tmp332 = tl.broadcast_to(tmp331, [XBLOCK])
    tmp335 = tl.load(in_ptr8 + (2))
    tmp336 = tl.broadcast_to(tmp335, [XBLOCK])
    tmp339 = tl.load(in_ptr8 + (3))
    tmp340 = tl.broadcast_to(tmp339, [XBLOCK])
    tmp347 = tl.load(in_ptr8 + (4))
    tmp348 = tl.broadcast_to(tmp347, [XBLOCK])
    tmp350 = tl.load(in_ptr8 + (5))
    tmp351 = tl.broadcast_to(tmp350, [XBLOCK])
    tmp354 = tl.load(in_ptr8 + (6))
    tmp355 = tl.broadcast_to(tmp354, [XBLOCK])
    tmp358 = tl.load(in_ptr8 + (7))
    tmp359 = tl.broadcast_to(tmp358, [XBLOCK])
    tmp363 = tl.load(in_ptr8 + (8))
    tmp364 = tl.broadcast_to(tmp363, [XBLOCK])
    tmp366 = tl.load(in_ptr8 + (9))
    tmp367 = tl.broadcast_to(tmp366, [XBLOCK])
    tmp370 = tl.load(in_ptr8 + (10))
    tmp371 = tl.broadcast_to(tmp370, [XBLOCK])
    tmp374 = tl.load(in_ptr8 + (11))
    tmp375 = tl.broadcast_to(tmp374, [XBLOCK])
    tmp584 = tl.load(in_out_ptr2 + (x0), xmask).to(tl.int1)
    tmp585 = tl.load(in_ptr9 + (x0), xmask).to(tl.int1)
    tmp586 = tl.load(in_ptr10 + (x0), xmask)
    tmp595 = tl.load(in_ptr11 + (x0), xmask)
    tmp601 = tl.load(in_ptr12 + (x0), xmask)
    tmp607 = tl.load(in_ptr14 + (x0), xmask)
    tmp612 = tl.load(in_ptr15 + (x0), xmask)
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
    tmp26 = tl.full([1], 1, tl.int64)
    tmp27 = tmp25 + tmp26
    tmp28 = tl.full([1], 0, tl.int64)
    tmp29 = tmp27 >= tmp28
    tmp30 = tl.full([1], 1680, tl.int64)
    tmp31 = tmp27 < tmp30
    tmp32 = tmp29 & tmp31
    tmp33 = triton_helpers.maximum(tmp27, tmp28)
    tmp34 = tl.full([1], 1679, tl.int64)
    tmp35 = triton_helpers.minimum(tmp33, tmp34)
    tmp36 = tmp25 + tmp28
    tmp37 = tmp36 >= tmp28
    tmp38 = tmp36 < tmp30
    tmp39 = tmp37 & tmp38
    tmp40 = triton_helpers.maximum(tmp36, tmp28)
    tmp41 = triton_helpers.minimum(tmp40, tmp34)
    tmp43 = (tmp42 / tmp6)
    tmp44 = tmp43 * tmp8
    tmp45 = tmp44 + tmp8
    tmp46 = tmp5 - tmp45
    tmp47 = tl.full([1], 1760.0, tl.float64)
    tmp48 = tmp46 * tmp47
    tmp49 = tmp48 == tmp13
    tmp50 = tmp48 == tmp15
    tmp51 = libdevice.isnan(tmp48).to(tl.int1)
    tmp52 = tl.where(tmp51, tmp18, tmp48)
    tmp53 = tl.where(tmp50, tmp18, tmp52)
    tmp54 = tl.where(tmp49, tmp21, tmp53)
    tmp55 = tmp54 - tmp8
    tmp56 = libdevice.floor(tmp55)
    tmp57 = tmp56.to(tl.int64)
    tmp58 = tmp57 + tmp28
    tmp59 = tmp58 >= tmp28
    tmp60 = tl.full([1], 1760, tl.int64)
    tmp61 = tmp58 < tmp60
    tmp62 = triton_helpers.maximum(tmp58, tmp28)
    tmp63 = tmp57 + tmp26
    tmp64 = tmp63 >= tmp28
    tmp65 = tmp63 < tmp60
    tmp66 = triton_helpers.maximum(tmp63, tmp28)
    tmp69 = tmp68 == tmp68
    tmp70 = tl_math.abs(tmp68)
    tmp71 = tmp70 != tmp13
    tmp72 = tmp69 & tmp71
    tmp73 = tmp67 & tmp72
    tmp74 = tl.full([1], 1e-10, tl.float64)
    tmp75 = tmp68 > tmp74
    tmp76 = tmp73 & tmp75
    tmp79 = (tmp78 / tmp6)
    tmp80 = tl.full([1], 0.0, tl.float64)
    tmp81 = tmp79 >= tmp80
    tmp82 = tmp77 & tmp81
    tmp83 = tmp79 <= tmp5
    tmp84 = tmp82 & tmp83
    tmp86 = tmp84 & tmp85
    tmp87 = tmp76 & tmp86
    tmp88 = tmp32 & tmp59
    tmp89 = tmp88 & tmp61
    tmp90 = tmp87 & tmp89
    tmp91 = tmp39 & tmp64
    tmp92 = tmp91 & tmp65
    tmp93 = tmp87 & tmp92
    tmp96 = tmp35.to(tl.float64)
    tmp97 = tmp96 + tmp8
    tmp98 = tl.full([1], 0.0005952380952380953, tl.float64)
    tmp99 = tmp97 * tmp98
    tmp100 = tl.full([1], 2.0, tl.float64)
    tmp101 = tmp99 * tmp100
    tmp102 = tmp101 - tmp5
    tmp103 = tmp95 * tmp102
    tmp106 = tl.full([1], 1759, tl.int64)
    tmp107 = triton_helpers.minimum(tmp62, tmp106)
    tmp108 = tmp107.to(tl.float64)
    tmp109 = tmp108 + tmp8
    tmp110 = tl.full([1], 0.0005681818181818182, tl.float64)
    tmp111 = tmp109 * tmp110
    tmp112 = tmp111 * tmp100
    tmp113 = tmp5 - tmp112
    tmp114 = tmp105 * tmp113
    tmp115 = tmp103 + tmp114
    tmp118 = tl.full([XBLOCK], 1760, tl.int32)
    tmp119 = tmp107 + tmp118
    tmp120 = tmp107 < 0
    tmp121 = tl.where(tmp120, tmp119, tmp107)
    tl.device_assert(((0 <= tmp121) & (tmp121 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp121 < 1760")
    tmp123 = tl.full([XBLOCK], 1680, tl.int32)
    tmp124 = tmp35 + tmp123
    tmp125 = tmp35 < 0
    tmp126 = tl.where(tmp125, tmp124, tmp35)
    tl.device_assert(((0 <= tmp126) & (tmp126 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp126 < 1680")
    tmp128 = tl.load(in_ptr7 + (tmp126 + 1680*tmp121), xmask, eviction_policy='evict_last')
    tmp129 = tmp128.to(tl.float64)
    tmp130 = tmp117 * tmp129
    tmp131 = tmp115 + tmp130
    tmp134 = tmp133 * tmp5
    tmp135 = tmp131 + tmp134
    tmp136 = tmp97 + tmp5
    tmp137 = tmp136 * tmp98
    tmp138 = tmp137 * tmp100
    tmp139 = tmp138 - tmp5
    tmp140 = tmp95 * tmp139
    tmp141 = tmp140 + tmp114
    tmp142 = tmp141 + tmp130
    tmp143 = tmp142 + tmp134
    tmp144 = tmp109 + tmp5
    tmp145 = tmp144 * tmp110
    tmp146 = tmp145 * tmp100
    tmp147 = tmp5 - tmp146
    tmp148 = tmp105 * tmp147
    tmp149 = tmp103 + tmp148
    tmp150 = tmp149 + tmp130
    tmp151 = tmp150 + tmp134
    tmp154 = tmp153 * tmp102
    tmp157 = tmp156 * tmp113
    tmp158 = tmp154 + tmp157
    tmp161 = tmp160 * tmp129
    tmp162 = tmp158 + tmp161
    tmp165 = tmp164 * tmp5
    tmp166 = tmp162 + tmp165
    tmp167 = tmp153 * tmp139
    tmp168 = tmp167 + tmp157
    tmp169 = tmp168 + tmp161
    tmp170 = tmp169 + tmp165
    tmp171 = tmp156 * tmp147
    tmp172 = tmp154 + tmp171
    tmp173 = tmp172 + tmp161
    tmp174 = tmp173 + tmp165
    tmp177 = tmp176 * tmp102
    tmp180 = tmp179 * tmp113
    tmp181 = tmp177 + tmp180
    tmp184 = tmp183 * tmp129
    tmp185 = tmp181 + tmp184
    tmp188 = tmp187 * tmp5
    tmp189 = tmp185 + tmp188
    tmp190 = tmp176 * tmp139
    tmp191 = tmp190 + tmp180
    tmp192 = tmp191 + tmp184
    tmp193 = tmp192 + tmp188
    tmp194 = tmp179 * tmp147
    tmp195 = tmp177 + tmp194
    tmp196 = tmp195 + tmp184
    tmp197 = tmp196 + tmp188
    tmp200 = tmp199 * tmp102
    tmp203 = tmp202 * tmp113
    tmp204 = tmp200 + tmp203
    tmp207 = tmp206 * tmp129
    tmp208 = tmp204 + tmp207
    tmp211 = tmp210 * tmp5
    tmp212 = tmp208 + tmp211
    tmp213 = tmp199 * tmp139
    tmp214 = tmp213 + tmp203
    tmp215 = tmp214 + tmp207
    tmp216 = tmp215 + tmp211
    tmp217 = tmp202 * tmp147
    tmp218 = tmp200 + tmp217
    tmp219 = tmp218 + tmp207
    tmp220 = tmp219 + tmp211
    tmp221 = tmp41.to(tl.float64)
    tmp222 = tmp221 + tmp8
    tmp223 = tmp222 * tmp98
    tmp224 = tmp223 * tmp100
    tmp225 = tmp224 - tmp5
    tmp226 = tmp95 * tmp225
    tmp227 = triton_helpers.minimum(tmp66, tmp106)
    tmp228 = tmp227.to(tl.float64)
    tmp229 = tmp228 + tmp8
    tmp230 = tmp229 * tmp110
    tmp231 = tmp230 * tmp100
    tmp232 = tmp5 - tmp231
    tmp233 = tmp105 * tmp232
    tmp234 = tmp226 + tmp233
    tmp235 = tmp227 + tmp118
    tmp236 = tmp227 < 0
    tmp237 = tl.where(tmp236, tmp235, tmp227)
    tl.device_assert(((0 <= tmp237) & (tmp237 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp237 < 1760")
    tmp239 = tmp41 + tmp123
    tmp240 = tmp41 < 0
    tmp241 = tl.where(tmp240, tmp239, tmp41)
    tl.device_assert(((0 <= tmp241) & (tmp241 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp241 < 1680")
    tmp243 = tl.load(in_ptr7 + (tmp241 + 1680*tmp237), xmask, eviction_policy='evict_last')
    tmp244 = tmp243.to(tl.float64)
    tmp245 = tmp117 * tmp244
    tmp246 = tmp234 + tmp245
    tmp247 = tmp246 + tmp134
    tmp248 = tmp222 + tmp5
    tmp249 = tmp248 * tmp98
    tmp250 = tmp249 * tmp100
    tmp251 = tmp250 - tmp5
    tmp252 = tmp95 * tmp251
    tmp253 = tmp252 + tmp233
    tmp254 = tmp253 + tmp245
    tmp255 = tmp254 + tmp134
    tmp256 = tmp229 + tmp5
    tmp257 = tmp256 * tmp110
    tmp258 = tmp257 * tmp100
    tmp259 = tmp5 - tmp258
    tmp260 = tmp105 * tmp259
    tmp261 = tmp226 + tmp260
    tmp262 = tmp261 + tmp245
    tmp263 = tmp262 + tmp134
    tmp264 = tmp153 * tmp225
    tmp265 = tmp156 * tmp232
    tmp266 = tmp264 + tmp265
    tmp267 = tmp160 * tmp244
    tmp268 = tmp266 + tmp267
    tmp269 = tmp268 + tmp165
    tmp270 = tmp153 * tmp251
    tmp271 = tmp270 + tmp265
    tmp272 = tmp271 + tmp267
    tmp273 = tmp272 + tmp165
    tmp274 = tmp156 * tmp259
    tmp275 = tmp264 + tmp274
    tmp276 = tmp275 + tmp267
    tmp277 = tmp276 + tmp165
    tmp278 = tmp176 * tmp225
    tmp279 = tmp179 * tmp232
    tmp280 = tmp278 + tmp279
    tmp281 = tmp183 * tmp244
    tmp282 = tmp280 + tmp281
    tmp283 = tmp282 + tmp188
    tmp284 = tmp176 * tmp251
    tmp285 = tmp284 + tmp279
    tmp286 = tmp285 + tmp281
    tmp287 = tmp286 + tmp188
    tmp288 = tmp179 * tmp259
    tmp289 = tmp278 + tmp288
    tmp290 = tmp289 + tmp281
    tmp291 = tmp290 + tmp188
    tmp292 = tmp199 * tmp225
    tmp293 = tmp202 * tmp232
    tmp294 = tmp292 + tmp293
    tmp295 = tmp206 * tmp244
    tmp296 = tmp294 + tmp295
    tmp297 = tmp296 + tmp211
    tmp298 = tmp199 * tmp251
    tmp299 = tmp298 + tmp293
    tmp300 = tmp299 + tmp295
    tmp301 = tmp300 + tmp211
    tmp302 = tmp202 * tmp259
    tmp303 = tmp292 + tmp302
    tmp304 = tmp303 + tmp295
    tmp305 = tmp304 + tmp211
    tmp308 = tl_math.abs(tmp166)
    tmp309 = tmp308 > tmp3
    tmp310 = tl.where(tmp309, tmp166, tmp5)
    tmp311 = (tmp135 / tmp310)
    tmp312 = tmp307 * tmp311
    tmp315 = (tmp189 / tmp310)
    tmp316 = tmp314 * tmp315
    tmp317 = tmp312 + tmp316
    tmp320 = (tmp212 / tmp310)
    tmp321 = tmp319 * tmp320
    tmp322 = tmp317 + tmp321
    tmp325 = (tmp166 / tmp310)
    tmp326 = tmp324 * tmp325
    tmp327 = tmp322 + tmp326
    tmp330 = tmp329 * tmp311
    tmp333 = tmp332 * tmp315
    tmp334 = tmp330 + tmp333
    tmp337 = tmp336 * tmp320
    tmp338 = tmp334 + tmp337
    tmp341 = tmp340 * tmp325
    tmp342 = tmp338 + tmp341
    tmp343 = tl_math.abs(tmp327)
    tmp344 = tmp343 > tmp3
    tmp345 = tl.where(tmp344, tmp327, tmp5)
    tmp346 = (tmp342 / tmp345)
    tmp349 = tmp348 * tmp311
    tmp352 = tmp351 * tmp315
    tmp353 = tmp349 + tmp352
    tmp356 = tmp355 * tmp320
    tmp357 = tmp353 + tmp356
    tmp360 = tmp359 * tmp325
    tmp361 = tmp357 + tmp360
    tmp362 = (tmp361 / tmp345)
    tmp365 = tmp364 * tmp311
    tmp368 = tmp367 * tmp315
    tmp369 = tmp365 + tmp368
    tmp372 = tmp371 * tmp320
    tmp373 = tmp369 + tmp372
    tmp376 = tmp375 * tmp325
    tmp377 = tmp373 + tmp376
    tmp378 = (tmp377 / tmp345)
    tmp379 = tl_math.abs(tmp170)
    tmp380 = tmp379 > tmp3
    tmp381 = tl.where(tmp380, tmp170, tmp5)
    tmp382 = (tmp143 / tmp381)
    tmp383 = tmp307 * tmp382
    tmp384 = (tmp193 / tmp381)
    tmp385 = tmp314 * tmp384
    tmp386 = tmp383 + tmp385
    tmp387 = (tmp216 / tmp381)
    tmp388 = tmp319 * tmp387
    tmp389 = tmp386 + tmp388
    tmp390 = (tmp170 / tmp381)
    tmp391 = tmp324 * tmp390
    tmp392 = tmp389 + tmp391
    tmp393 = tmp329 * tmp382
    tmp394 = tmp332 * tmp384
    tmp395 = tmp393 + tmp394
    tmp396 = tmp336 * tmp387
    tmp397 = tmp395 + tmp396
    tmp398 = tmp340 * tmp390
    tmp399 = tmp397 + tmp398
    tmp400 = tl_math.abs(tmp392)
    tmp401 = tmp400 > tmp3
    tmp402 = tl.where(tmp401, tmp392, tmp5)
    tmp403 = (tmp399 / tmp402)
    tmp404 = tmp348 * tmp382
    tmp405 = tmp351 * tmp384
    tmp406 = tmp404 + tmp405
    tmp407 = tmp355 * tmp387
    tmp408 = tmp406 + tmp407
    tmp409 = tmp359 * tmp390
    tmp410 = tmp408 + tmp409
    tmp411 = (tmp410 / tmp402)
    tmp412 = tmp364 * tmp382
    tmp413 = tmp367 * tmp384
    tmp414 = tmp412 + tmp413
    tmp415 = tmp371 * tmp387
    tmp416 = tmp414 + tmp415
    tmp417 = tmp375 * tmp390
    tmp418 = tmp416 + tmp417
    tmp419 = (tmp418 / tmp402)
    tmp420 = tl_math.abs(tmp174)
    tmp421 = tmp420 > tmp3
    tmp422 = tl.where(tmp421, tmp174, tmp5)
    tmp423 = (tmp151 / tmp422)
    tmp424 = tmp307 * tmp423
    tmp425 = (tmp197 / tmp422)
    tmp426 = tmp314 * tmp425
    tmp427 = tmp424 + tmp426
    tmp428 = (tmp220 / tmp422)
    tmp429 = tmp319 * tmp428
    tmp430 = tmp427 + tmp429
    tmp431 = (tmp174 / tmp422)
    tmp432 = tmp324 * tmp431
    tmp433 = tmp430 + tmp432
    tmp434 = tmp329 * tmp423
    tmp435 = tmp332 * tmp425
    tmp436 = tmp434 + tmp435
    tmp437 = tmp336 * tmp428
    tmp438 = tmp436 + tmp437
    tmp439 = tmp340 * tmp431
    tmp440 = tmp438 + tmp439
    tmp441 = tl_math.abs(tmp433)
    tmp442 = tmp441 > tmp3
    tmp443 = tl.where(tmp442, tmp433, tmp5)
    tmp444 = (tmp440 / tmp443)
    tmp445 = tmp348 * tmp423
    tmp446 = tmp351 * tmp425
    tmp447 = tmp445 + tmp446
    tmp448 = tmp355 * tmp428
    tmp449 = tmp447 + tmp448
    tmp450 = tmp359 * tmp431
    tmp451 = tmp449 + tmp450
    tmp452 = (tmp451 / tmp443)
    tmp453 = tmp364 * tmp423
    tmp454 = tmp367 * tmp425
    tmp455 = tmp453 + tmp454
    tmp456 = tmp371 * tmp428
    tmp457 = tmp455 + tmp456
    tmp458 = tmp375 * tmp431
    tmp459 = tmp457 + tmp458
    tmp460 = (tmp459 / tmp443)
    tmp461 = tl_math.abs(tmp269)
    tmp462 = tmp461 > tmp3
    tmp463 = tl.where(tmp462, tmp269, tmp5)
    tmp464 = (tmp247 / tmp463)
    tmp465 = tmp307 * tmp464
    tmp466 = (tmp283 / tmp463)
    tmp467 = tmp314 * tmp466
    tmp468 = tmp465 + tmp467
    tmp469 = (tmp297 / tmp463)
    tmp470 = tmp319 * tmp469
    tmp471 = tmp468 + tmp470
    tmp472 = (tmp269 / tmp463)
    tmp473 = tmp324 * tmp472
    tmp474 = tmp471 + tmp473
    tmp475 = tmp329 * tmp464
    tmp476 = tmp332 * tmp466
    tmp477 = tmp475 + tmp476
    tmp478 = tmp336 * tmp469
    tmp479 = tmp477 + tmp478
    tmp480 = tmp340 * tmp472
    tmp481 = tmp479 + tmp480
    tmp482 = tl_math.abs(tmp474)
    tmp483 = tmp482 > tmp3
    tmp484 = tl.where(tmp483, tmp474, tmp5)
    tmp485 = (tmp481 / tmp484)
    tmp486 = tmp348 * tmp464
    tmp487 = tmp351 * tmp466
    tmp488 = tmp486 + tmp487
    tmp489 = tmp355 * tmp469
    tmp490 = tmp488 + tmp489
    tmp491 = tmp359 * tmp472
    tmp492 = tmp490 + tmp491
    tmp493 = (tmp492 / tmp484)
    tmp494 = tmp364 * tmp464
    tmp495 = tmp367 * tmp466
    tmp496 = tmp494 + tmp495
    tmp497 = tmp371 * tmp469
    tmp498 = tmp496 + tmp497
    tmp499 = tmp375 * tmp472
    tmp500 = tmp498 + tmp499
    tmp501 = (tmp500 / tmp484)
    tmp502 = tl_math.abs(tmp273)
    tmp503 = tmp502 > tmp3
    tmp504 = tl.where(tmp503, tmp273, tmp5)
    tmp505 = (tmp255 / tmp504)
    tmp506 = tmp307 * tmp505
    tmp507 = (tmp287 / tmp504)
    tmp508 = tmp314 * tmp507
    tmp509 = tmp506 + tmp508
    tmp510 = (tmp301 / tmp504)
    tmp511 = tmp319 * tmp510
    tmp512 = tmp509 + tmp511
    tmp513 = (tmp273 / tmp504)
    tmp514 = tmp324 * tmp513
    tmp515 = tmp512 + tmp514
    tmp516 = tmp329 * tmp505
    tmp517 = tmp332 * tmp507
    tmp518 = tmp516 + tmp517
    tmp519 = tmp336 * tmp510
    tmp520 = tmp518 + tmp519
    tmp521 = tmp340 * tmp513
    tmp522 = tmp520 + tmp521
    tmp523 = tl_math.abs(tmp515)
    tmp524 = tmp523 > tmp3
    tmp525 = tl.where(tmp524, tmp515, tmp5)
    tmp526 = (tmp522 / tmp525)
    tmp527 = tmp348 * tmp505
    tmp528 = tmp351 * tmp507
    tmp529 = tmp527 + tmp528
    tmp530 = tmp355 * tmp510
    tmp531 = tmp529 + tmp530
    tmp532 = tmp359 * tmp513
    tmp533 = tmp531 + tmp532
    tmp534 = (tmp533 / tmp525)
    tmp535 = tmp364 * tmp505
    tmp536 = tmp367 * tmp507
    tmp537 = tmp535 + tmp536
    tmp538 = tmp371 * tmp510
    tmp539 = tmp537 + tmp538
    tmp540 = tmp375 * tmp513
    tmp541 = tmp539 + tmp540
    tmp542 = (tmp541 / tmp525)
    tmp543 = tl_math.abs(tmp277)
    tmp544 = tmp543 > tmp3
    tmp545 = tl.where(tmp544, tmp277, tmp5)
    tmp546 = (tmp263 / tmp545)
    tmp547 = tmp307 * tmp546
    tmp548 = (tmp291 / tmp545)
    tmp549 = tmp314 * tmp548
    tmp550 = tmp547 + tmp549
    tmp551 = (tmp305 / tmp545)
    tmp552 = tmp319 * tmp551
    tmp553 = tmp550 + tmp552
    tmp554 = (tmp277 / tmp545)
    tmp555 = tmp324 * tmp554
    tmp556 = tmp553 + tmp555
    tmp557 = tmp329 * tmp546
    tmp558 = tmp332 * tmp548
    tmp559 = tmp557 + tmp558
    tmp560 = tmp336 * tmp551
    tmp561 = tmp559 + tmp560
    tmp562 = tmp340 * tmp554
    tmp563 = tmp561 + tmp562
    tmp564 = tl_math.abs(tmp556)
    tmp565 = tmp564 > tmp3
    tmp566 = tl.where(tmp565, tmp556, tmp5)
    tmp567 = (tmp563 / tmp566)
    tmp568 = tmp348 * tmp546
    tmp569 = tmp351 * tmp548
    tmp570 = tmp568 + tmp569
    tmp571 = tmp355 * tmp551
    tmp572 = tmp570 + tmp571
    tmp573 = tmp359 * tmp554
    tmp574 = tmp572 + tmp573
    tmp575 = (tmp574 / tmp566)
    tmp576 = tmp364 * tmp546
    tmp577 = tmp367 * tmp548
    tmp578 = tmp576 + tmp577
    tmp579 = tmp371 * tmp551
    tmp580 = tmp578 + tmp579
    tmp581 = tmp375 * tmp554
    tmp582 = tmp580 + tmp581
    tmp583 = (tmp582 / tmp566)
    tmp587 = tmp586 == tmp586
    tmp588 = tl_math.abs(tmp586)
    tmp589 = tmp588 != tmp13
    tmp590 = tmp587 & tmp589
    tmp591 = tmp585 & tmp590
    tmp592 = tmp586 > tmp74
    tmp593 = tmp591 & tmp592
    tmp594 = tmp584 & tmp593
    tmp596 = triton_helpers.minimum(tmp595, tmp106)
    tmp597 = tmp596 + tmp118
    tmp598 = tmp596 < 0
    tmp599 = tl.where(tmp598, tmp597, tmp596)
    tl.device_assert(((0 <= tmp599) & (tmp599 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp599 < 1760")
    tmp602 = tmp601 + tmp123
    tmp603 = tmp601 < 0
    tmp604 = tl.where(tmp603, tmp602, tmp601)
    tl.device_assert(((0 <= tmp604) & (tmp604 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp604 < 1680")
    tmp606 = tl.load(in_ptr13 + (2*tmp604 + 3360*tmp599), xmask, eviction_policy='evict_last')
    tmp608 = tmp607 + tmp118
    tmp609 = tmp607 < 0
    tmp610 = tl.where(tmp609, tmp608, tmp607)
    tl.device_assert(((0 <= tmp610) & (tmp610 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp610 < 1760")
    tmp613 = tmp612 + tmp123
    tmp614 = tmp612 < 0
    tmp615 = tl.where(tmp614, tmp613, tmp612)
    tl.device_assert(((0 <= tmp615) & (tmp615 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp615 < 1680")
    tmp617 = tl.load(in_ptr13 + (59136000 + 2*tmp615 + 3360*tmp610), xmask, eviction_policy='evict_last')
    tmp618 = tmp606 == tmp617
    tmp619 = tmp618 == 0
    tmp620 = tmp619.to(tl.int64)
    tmp621 = (tmp620 != 0)
    tmp622 = tl.load(in_ptr13 + (1 + 2*tmp604 + 3360*tmp599), xmask, eviction_policy='evict_last')
    tmp623 = tl.load(in_ptr13 + (59136001 + 2*tmp615 + 3360*tmp610), xmask, eviction_policy='evict_last')
    tmp624 = tmp622 == tmp623
    tmp625 = tmp624 == 0
    tmp626 = tmp625.to(tl.int64)
    tmp627 = (tmp626 != 0)
    tmp628 = tmp621 | tmp627
    tmp629 = tmp628 == 0
    tmp630 = tmp594 & tmp629
    tmp631 = tl.load(in_ptr16 + (1 + 4*tmp604 + 6720*tmp599), xmask, eviction_policy='evict_last')
    tmp632 = tl.load(in_ptr16 + (59136001 + 4*tmp615 + 6720*tmp610), xmask, eviction_policy='evict_last')
    tmp633 = tmp631 - tmp632
    tmp634 = tl_math.abs(tmp633)
    tmp635 = tl.load(in_ptr16 + (1 + 4*tmp126 + 6720*tmp121), xmask, eviction_policy='evict_last')
    tmp636 = tmp635 - tmp632
    tmp637 = tl_math.abs(tmp636)
    tl.store(out_ptr0 + (x0), tmp35, xmask)
    tl.store(out_ptr1 + (x0), tmp41, xmask)
    tl.store(out_ptr4 + (x0), tmp62, xmask)
    tl.store(out_ptr7 + (x0), tmp66, xmask)
    tl.store(in_out_ptr0 + (x0), tmp90, xmask)
    tl.store(in_out_ptr1 + (x0), tmp93, xmask)
    tl.store(out_ptr33 + (x0), tmp346, xmask)
    tl.store(out_ptr34 + (x0), tmp362, xmask)
    tl.store(out_ptr35 + (x0), tmp378, xmask)
    tl.store(out_ptr37 + (x0), tmp403, xmask)
    tl.store(out_ptr38 + (x0), tmp411, xmask)
    tl.store(out_ptr39 + (x0), tmp419, xmask)
    tl.store(out_ptr41 + (x0), tmp444, xmask)
    tl.store(out_ptr42 + (x0), tmp452, xmask)
    tl.store(out_ptr43 + (x0), tmp460, xmask)
    tl.store(out_ptr45 + (x0), tmp485, xmask)
    tl.store(out_ptr46 + (x0), tmp493, xmask)
    tl.store(out_ptr47 + (x0), tmp501, xmask)
    tl.store(out_ptr49 + (x0), tmp526, xmask)
    tl.store(out_ptr50 + (x0), tmp534, xmask)
    tl.store(out_ptr51 + (x0), tmp542, xmask)
    tl.store(out_ptr53 + (x0), tmp567, xmask)
    tl.store(out_ptr54 + (x0), tmp575, xmask)
    tl.store(out_ptr55 + (x0), tmp583, xmask)
    tl.store(in_out_ptr2 + (x0), tmp630, xmask)
    tl.store(out_ptr56 + (x0), tmp634, xmask)
    tl.store(out_ptr57 + (x0), tmp637, xmask)

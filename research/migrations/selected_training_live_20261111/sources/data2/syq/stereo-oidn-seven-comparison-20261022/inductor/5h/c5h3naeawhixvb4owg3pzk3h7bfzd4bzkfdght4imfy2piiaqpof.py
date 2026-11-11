
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_out_ptr1': '*i1', 'in_out_ptr2': '*i1', 'in_out_ptr3': '*i1', 'in_ptr0': '*i1', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*i1', 'in_ptr4': '*fp64', 'in_ptr5': '*i1', 'in_ptr6': '*fp64', 'in_ptr7': '*fp32', 'in_ptr8': '*fp64', 'out_ptr3': '*i64', 'out_ptr4': '*i64', 'out_ptr5': '*i64', 'out_ptr6': '*i64', 'out_ptr9': '*i64', 'out_ptr12': '*i64', 'out_ptr13': '*i64', 'out_ptr16': '*i64', 'out_ptr30': '*fp64', 'out_ptr31': '*fp64', 'out_ptr32': '*fp64', 'out_ptr34': '*fp64', 'out_ptr35': '*fp64', 'out_ptr36': '*fp64', 'out_ptr38': '*fp64', 'out_ptr39': '*fp64', 'out_ptr40': '*fp64', 'out_ptr41': '*fp64', 'out_ptr42': '*fp64', 'out_ptr43': '*fp64', 'out_ptr44': '*fp64', 'out_ptr45': '*fp64', 'out_ptr46': '*fp64', 'out_ptr47': '*fp64', 'out_ptr48': '*fp64', 'out_ptr49': '*fp64', 'out_ptr50': '*fp64', 'out_ptr51': '*fp64', 'out_ptr52': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=84, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]], (24,): [['tt.divisibility', 16]], (25,): [['tt.divisibility', 16]], (26,): [['tt.divisibility', 16]], (27,): [['tt.divisibility', 16]], (28,): [['tt.divisibility', 16]], (29,): [['tt.divisibility', 16]], (30,): [['tt.divisibility', 16]], (31,): [['tt.divisibility', 16]], (32,): [['tt.divisibility', 16]], (33,): [['tt.divisibility', 16]], (34,): [['tt.divisibility', 16]], (35,): [['tt.divisibility', 16]], (36,): [['tt.divisibility', 16]], (37,): [['tt.divisibility', 16]], (38,): [['tt.divisibility', 16]], (39,): [['tt.divisibility', 16]], (40,): [['tt.divisibility', 16]], (41,): [['tt.divisibility', 16]], (42,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_div_eq_floor_ge_gt_index_le_lt_mul_nan_to_num_ne_ones_like_rsub_scalar_tensor_sub_where_3', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2', 'in_out_ptr3'], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 43, 'num_reduction': 0, 'backend_hash': '29F2B9B886C58616D2BB0E915E350E62F3834460A30F937A653E082AAE8DE289', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_div_eq_floor_ge_gt_index_le_lt_mul_nan_to_num_ne_ones_like_rsub_scalar_tensor_sub_where_3(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_out_ptr3, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr9, out_ptr12, out_ptr13, out_ptr16, out_ptr30, out_ptr31, out_ptr32, out_ptr34, out_ptr35, out_ptr36, out_ptr38, out_ptr39, out_ptr40, out_ptr41, out_ptr42, out_ptr43, out_ptr44, out_ptr45, out_ptr46, out_ptr47, out_ptr48, out_ptr49, out_ptr50, out_ptr51, out_ptr52, xnumel, XBLOCK : tl.constexpr):
    xnumel = 184800
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.int1)
    tmp4 = tl.load(in_ptr0 + (184832 + x0), xmask).to(tl.int1)
    tmp9 = tl.load(in_ptr0 + (369664 + x0), xmask).to(tl.int1)
    tmp14 = tl.load(in_ptr0 + (554496 + x0), xmask).to(tl.int1)
    tmp20 = tl.load(in_ptr1 + (x0), xmask)
    tmp24 = tl.load(in_ptr2 + (x0), xmask)
    tmp36 = tl.load(in_ptr2 + (184800 + x0), xmask)
    tmp92 = tl.load(in_ptr3 + (x0), xmask).to(tl.int1)
    tmp93 = tl.load(in_ptr4 + (x0), xmask)
    tmp102 = tl.load(in_ptr2 + (369600 + x0), xmask)
    tmp108 = tl.load(in_ptr5 + (x0), xmask).to(tl.int1)
    tmp134 = tl.load(in_ptr6 + (16))
    tmp135 = tl.broadcast_to(tmp134, [XBLOCK])
    tmp144 = tl.load(in_ptr6 + (17))
    tmp145 = tl.broadcast_to(tmp144, [XBLOCK])
    tmp156 = tl.load(in_ptr6 + (18))
    tmp157 = tl.broadcast_to(tmp156, [XBLOCK])
    tmp172 = tl.load(in_ptr6 + (19))
    tmp173 = tl.broadcast_to(tmp172, [XBLOCK])
    tmp192 = tl.load(in_ptr6 + (28))
    tmp193 = tl.broadcast_to(tmp192, [XBLOCK])
    tmp195 = tl.load(in_ptr6 + (29))
    tmp196 = tl.broadcast_to(tmp195, [XBLOCK])
    tmp199 = tl.load(in_ptr6 + (30))
    tmp200 = tl.broadcast_to(tmp199, [XBLOCK])
    tmp203 = tl.load(in_ptr6 + (31))
    tmp204 = tl.broadcast_to(tmp203, [XBLOCK])
    tmp215 = tl.load(in_ptr6 + (20))
    tmp216 = tl.broadcast_to(tmp215, [XBLOCK])
    tmp218 = tl.load(in_ptr6 + (21))
    tmp219 = tl.broadcast_to(tmp218, [XBLOCK])
    tmp222 = tl.load(in_ptr6 + (22))
    tmp223 = tl.broadcast_to(tmp222, [XBLOCK])
    tmp226 = tl.load(in_ptr6 + (23))
    tmp227 = tl.broadcast_to(tmp226, [XBLOCK])
    tmp238 = tl.load(in_ptr6 + (24))
    tmp239 = tl.broadcast_to(tmp238, [XBLOCK])
    tmp241 = tl.load(in_ptr6 + (25))
    tmp242 = tl.broadcast_to(tmp241, [XBLOCK])
    tmp245 = tl.load(in_ptr6 + (26))
    tmp246 = tl.broadcast_to(tmp245, [XBLOCK])
    tmp249 = tl.load(in_ptr6 + (27))
    tmp250 = tl.broadcast_to(tmp249, [XBLOCK])
    tmp261 = tl.load(in_ptr8 + (28))
    tmp262 = tl.broadcast_to(tmp261, [XBLOCK])
    tmp268 = tl.load(in_ptr8 + (29))
    tmp269 = tl.broadcast_to(tmp268, [XBLOCK])
    tmp273 = tl.load(in_ptr8 + (30))
    tmp274 = tl.broadcast_to(tmp273, [XBLOCK])
    tmp278 = tl.load(in_ptr8 + (31))
    tmp279 = tl.broadcast_to(tmp278, [XBLOCK])
    tmp283 = tl.load(in_ptr8 + (16))
    tmp284 = tl.broadcast_to(tmp283, [XBLOCK])
    tmp286 = tl.load(in_ptr8 + (17))
    tmp287 = tl.broadcast_to(tmp286, [XBLOCK])
    tmp290 = tl.load(in_ptr8 + (18))
    tmp291 = tl.broadcast_to(tmp290, [XBLOCK])
    tmp294 = tl.load(in_ptr8 + (19))
    tmp295 = tl.broadcast_to(tmp294, [XBLOCK])
    tmp302 = tl.load(in_ptr8 + (20))
    tmp303 = tl.broadcast_to(tmp302, [XBLOCK])
    tmp305 = tl.load(in_ptr8 + (21))
    tmp306 = tl.broadcast_to(tmp305, [XBLOCK])
    tmp309 = tl.load(in_ptr8 + (22))
    tmp310 = tl.broadcast_to(tmp309, [XBLOCK])
    tmp313 = tl.load(in_ptr8 + (23))
    tmp314 = tl.broadcast_to(tmp313, [XBLOCK])
    tmp318 = tl.load(in_ptr8 + (24))
    tmp319 = tl.broadcast_to(tmp318, [XBLOCK])
    tmp321 = tl.load(in_ptr8 + (25))
    tmp322 = tl.broadcast_to(tmp321, [XBLOCK])
    tmp325 = tl.load(in_ptr8 + (26))
    tmp326 = tl.broadcast_to(tmp325, [XBLOCK])
    tmp329 = tl.load(in_ptr8 + (27))
    tmp330 = tl.broadcast_to(tmp329, [XBLOCK])
    tmp1 = tmp0 == 0
    tmp2 = tmp1.to(tl.int64)
    tmp3 = (tmp2 != 0)
    tmp5 = tmp4 == 0
    tmp6 = tmp5.to(tl.int64)
    tmp7 = (tmp6 != 0)
    tmp8 = tmp3 | tmp7
    tmp10 = tmp9 == 0
    tmp11 = tmp10.to(tl.int64)
    tmp12 = (tmp11 != 0)
    tmp13 = tmp8 | tmp12
    tmp15 = tmp14 == 0
    tmp16 = tmp15.to(tl.int64)
    tmp17 = (tmp16 != 0)
    tmp18 = tmp13 | tmp17
    tmp19 = tmp18 == 0
    tmp21 = tl.full([1], 0.0, tl.float64)
    tmp22 = tmp20 > tmp21
    tmp23 = tmp19 & tmp22
    tmp25 = tl_math.abs(tmp20)
    tmp26 = tl.full([1], 1e-12, tl.float64)
    tmp27 = tmp25 > tmp26
    tmp28 = tl.full([1], 1.0, tl.float64)
    tmp29 = tl.where(tmp27, tmp20, tmp28)
    tmp30 = (tmp24 / tmp29)
    tmp31 = tl_math.abs(tmp30)
    tmp32 = tmp31 <= tmp28
    tmp33 = tmp32 == 0
    tmp34 = tmp33.to(tl.int64)
    tmp35 = (tmp34 != 0)
    tmp37 = (tmp36 / tmp29)
    tmp38 = tl_math.abs(tmp37)
    tmp39 = tmp38 <= tmp28
    tmp40 = tmp39 == 0
    tmp41 = tmp40.to(tl.int64)
    tmp42 = (tmp41 != 0)
    tmp43 = tmp35 | tmp42
    tmp44 = tmp43 == 0
    tmp45 = tmp23 & tmp44
    tmp46 = tl.full([1], 0.5, tl.float64)
    tmp47 = tmp30 * tmp46
    tmp48 = tmp47 + tmp46
    tmp49 = tl.full([1], 1680.0, tl.float64)
    tmp50 = tmp48 * tmp49
    tmp51 = tl.full([1], float("inf"), tl.float64)
    tmp52 = tmp50 == tmp51
    tmp53 = tl.full([1], float("-inf"), tl.float64)
    tmp54 = tmp50 == tmp53
    tmp55 = libdevice.isnan(tmp50).to(tl.int1)
    tmp56 = tl.full([1], -1000000000.0, tl.float64)
    tmp57 = tl.where(tmp55, tmp56, tmp50)
    tmp58 = tl.where(tmp54, tmp56, tmp57)
    tmp59 = tl.full([1], 1000000000.0, tl.float64)
    tmp60 = tl.where(tmp52, tmp59, tmp58)
    tmp61 = tmp60 - tmp46
    tmp62 = libdevice.floor(tmp61)
    tmp63 = tmp62.to(tl.int64)
    tmp64 = tl.full([1], 0, tl.int64)
    tmp65 = tmp63 + tmp64
    tmp66 = tmp65 >= tmp64
    tmp67 = tl.full([1], 1680, tl.int64)
    tmp68 = tmp65 < tmp67
    tmp69 = tmp66 & tmp68
    tmp70 = tmp37 * tmp46
    tmp71 = tmp70 + tmp46
    tmp72 = tmp28 - tmp71
    tmp73 = tl.full([1], 1760.0, tl.float64)
    tmp74 = tmp72 * tmp73
    tmp75 = tmp74 == tmp51
    tmp76 = tmp74 == tmp53
    tmp77 = libdevice.isnan(tmp74).to(tl.int1)
    tmp78 = tl.where(tmp77, tmp56, tmp74)
    tmp79 = tl.where(tmp76, tmp56, tmp78)
    tmp80 = tl.where(tmp75, tmp59, tmp79)
    tmp81 = tmp80 - tmp46
    tmp82 = libdevice.floor(tmp81)
    tmp83 = tmp82.to(tl.int64)
    tmp84 = tmp83 + tmp64
    tmp85 = tmp84 >= tmp64
    tmp86 = tl.full([1], 1760, tl.int64)
    tmp87 = tmp84 < tmp86
    tmp88 = triton_helpers.maximum(tmp84, tmp64)
    tmp89 = triton_helpers.maximum(tmp65, tmp64)
    tmp90 = tl.full([1], 1679, tl.int64)
    tmp91 = triton_helpers.minimum(tmp89, tmp90)
    tmp94 = tmp93 == tmp93
    tmp95 = tl_math.abs(tmp93)
    tmp96 = tmp95 != tmp51
    tmp97 = tmp94 & tmp96
    tmp98 = tmp92 & tmp97
    tmp99 = tl.full([1], 1e-10, tl.float64)
    tmp100 = tmp93 > tmp99
    tmp101 = tmp98 & tmp100
    tmp103 = (tmp102 / tmp29)
    tmp104 = tmp103 >= tmp21
    tmp105 = tmp45 & tmp104
    tmp106 = tmp103 <= tmp28
    tmp107 = tmp105 & tmp106
    tmp109 = tmp107 & tmp108
    tmp110 = tmp101 & tmp109
    tmp111 = tmp69 & tmp85
    tmp112 = tmp111 & tmp87
    tmp113 = tmp110 & tmp112
    tmp114 = tl.full([1], 1, tl.int64)
    tmp115 = tmp63 + tmp114
    tmp116 = tmp115 >= tmp64
    tmp117 = tmp115 < tmp67
    tmp118 = tmp116 & tmp117
    tmp119 = triton_helpers.maximum(tmp115, tmp64)
    tmp120 = triton_helpers.minimum(tmp119, tmp90)
    tmp121 = tmp83 + tmp114
    tmp122 = tmp121 >= tmp64
    tmp123 = tmp121 < tmp86
    tmp124 = triton_helpers.maximum(tmp121, tmp64)
    tmp125 = tmp118 & tmp85
    tmp126 = tmp125 & tmp87
    tmp127 = tmp110 & tmp126
    tmp128 = tmp69 & tmp122
    tmp129 = tmp128 & tmp123
    tmp130 = tmp110 & tmp129
    tmp131 = tmp118 & tmp122
    tmp132 = tmp131 & tmp123
    tmp133 = tmp110 & tmp132
    tmp136 = tmp91.to(tl.float64)
    tmp137 = tmp136 + tmp46
    tmp138 = tl.full([1], 0.0005952380952380953, tl.float64)
    tmp139 = tmp137 * tmp138
    tmp140 = tl.full([1], 2.0, tl.float64)
    tmp141 = tmp139 * tmp140
    tmp142 = tmp141 - tmp28
    tmp143 = tmp135 * tmp142
    tmp146 = tl.full([1], 1759, tl.int64)
    tmp147 = triton_helpers.minimum(tmp88, tmp146)
    tmp148 = tmp147.to(tl.float64)
    tmp149 = tmp148 + tmp46
    tmp150 = tl.full([1], 0.0005681818181818182, tl.float64)
    tmp151 = tmp149 * tmp150
    tmp152 = tmp151 * tmp140
    tmp153 = tmp28 - tmp152
    tmp154 = tmp145 * tmp153
    tmp155 = tmp143 + tmp154
    tmp158 = tl.full([XBLOCK], 1760, tl.int32)
    tmp159 = tmp147 + tmp158
    tmp160 = tmp147 < 0
    tmp161 = tl.where(tmp160, tmp159, tmp147)
    tl.device_assert(((0 <= tmp161) & (tmp161 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp161 < 1760")
    tmp163 = tl.full([XBLOCK], 1680, tl.int32)
    tmp164 = tmp91 + tmp163
    tmp165 = tmp91 < 0
    tmp166 = tl.where(tmp165, tmp164, tmp91)
    tl.device_assert(((0 <= tmp166) & (tmp166 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp166 < 1680")
    tmp168 = tl.load(in_ptr7 + (59136000 + tmp166 + 1680*tmp161), xmask, eviction_policy='evict_last')
    tmp169 = tmp168.to(tl.float64)
    tmp170 = tmp157 * tmp169
    tmp171 = tmp155 + tmp170
    tmp174 = tmp173 * tmp28
    tmp175 = tmp171 + tmp174
    tmp176 = tmp137 + tmp28
    tmp177 = tmp176 * tmp138
    tmp178 = tmp177 * tmp140
    tmp179 = tmp178 - tmp28
    tmp180 = tmp135 * tmp179
    tmp181 = tmp180 + tmp154
    tmp182 = tmp181 + tmp170
    tmp183 = tmp182 + tmp174
    tmp184 = tmp149 + tmp28
    tmp185 = tmp184 * tmp150
    tmp186 = tmp185 * tmp140
    tmp187 = tmp28 - tmp186
    tmp188 = tmp145 * tmp187
    tmp189 = tmp143 + tmp188
    tmp190 = tmp189 + tmp170
    tmp191 = tmp190 + tmp174
    tmp194 = tmp193 * tmp142
    tmp197 = tmp196 * tmp153
    tmp198 = tmp194 + tmp197
    tmp201 = tmp200 * tmp169
    tmp202 = tmp198 + tmp201
    tmp205 = tmp204 * tmp28
    tmp206 = tmp202 + tmp205
    tmp207 = tmp193 * tmp179
    tmp208 = tmp207 + tmp197
    tmp209 = tmp208 + tmp201
    tmp210 = tmp209 + tmp205
    tmp211 = tmp196 * tmp187
    tmp212 = tmp194 + tmp211
    tmp213 = tmp212 + tmp201
    tmp214 = tmp213 + tmp205
    tmp217 = tmp216 * tmp142
    tmp220 = tmp219 * tmp153
    tmp221 = tmp217 + tmp220
    tmp224 = tmp223 * tmp169
    tmp225 = tmp221 + tmp224
    tmp228 = tmp227 * tmp28
    tmp229 = tmp225 + tmp228
    tmp230 = tmp216 * tmp179
    tmp231 = tmp230 + tmp220
    tmp232 = tmp231 + tmp224
    tmp233 = tmp232 + tmp228
    tmp234 = tmp219 * tmp187
    tmp235 = tmp217 + tmp234
    tmp236 = tmp235 + tmp224
    tmp237 = tmp236 + tmp228
    tmp240 = tmp239 * tmp142
    tmp243 = tmp242 * tmp153
    tmp244 = tmp240 + tmp243
    tmp247 = tmp246 * tmp169
    tmp248 = tmp244 + tmp247
    tmp251 = tmp250 * tmp28
    tmp252 = tmp248 + tmp251
    tmp253 = tmp239 * tmp179
    tmp254 = tmp253 + tmp243
    tmp255 = tmp254 + tmp247
    tmp256 = tmp255 + tmp251
    tmp257 = tmp242 * tmp187
    tmp258 = tmp240 + tmp257
    tmp259 = tmp258 + tmp247
    tmp260 = tmp259 + tmp251
    tmp263 = tl_math.abs(tmp206)
    tmp264 = tmp263 > tmp26
    tmp265 = tl.where(tmp264, tmp206, tmp28)
    tmp266 = (tmp175 / tmp265)
    tmp267 = tmp262 * tmp266
    tmp270 = (tmp229 / tmp265)
    tmp271 = tmp269 * tmp270
    tmp272 = tmp267 + tmp271
    tmp275 = (tmp252 / tmp265)
    tmp276 = tmp274 * tmp275
    tmp277 = tmp272 + tmp276
    tmp280 = (tmp206 / tmp265)
    tmp281 = tmp279 * tmp280
    tmp282 = tmp277 + tmp281
    tmp285 = tmp284 * tmp266
    tmp288 = tmp287 * tmp270
    tmp289 = tmp285 + tmp288
    tmp292 = tmp291 * tmp275
    tmp293 = tmp289 + tmp292
    tmp296 = tmp295 * tmp280
    tmp297 = tmp293 + tmp296
    tmp298 = tl_math.abs(tmp282)
    tmp299 = tmp298 > tmp26
    tmp300 = tl.where(tmp299, tmp282, tmp28)
    tmp301 = (tmp297 / tmp300)
    tmp304 = tmp303 * tmp266
    tmp307 = tmp306 * tmp270
    tmp308 = tmp304 + tmp307
    tmp311 = tmp310 * tmp275
    tmp312 = tmp308 + tmp311
    tmp315 = tmp314 * tmp280
    tmp316 = tmp312 + tmp315
    tmp317 = (tmp316 / tmp300)
    tmp320 = tmp319 * tmp266
    tmp323 = tmp322 * tmp270
    tmp324 = tmp320 + tmp323
    tmp327 = tmp326 * tmp275
    tmp328 = tmp324 + tmp327
    tmp331 = tmp330 * tmp280
    tmp332 = tmp328 + tmp331
    tmp333 = (tmp332 / tmp300)
    tmp334 = tl_math.abs(tmp210)
    tmp335 = tmp334 > tmp26
    tmp336 = tl.where(tmp335, tmp210, tmp28)
    tmp337 = (tmp183 / tmp336)
    tmp338 = tmp262 * tmp337
    tmp339 = (tmp233 / tmp336)
    tmp340 = tmp269 * tmp339
    tmp341 = tmp338 + tmp340
    tmp342 = (tmp256 / tmp336)
    tmp343 = tmp274 * tmp342
    tmp344 = tmp341 + tmp343
    tmp345 = (tmp210 / tmp336)
    tmp346 = tmp279 * tmp345
    tmp347 = tmp344 + tmp346
    tmp348 = tmp284 * tmp337
    tmp349 = tmp287 * tmp339
    tmp350 = tmp348 + tmp349
    tmp351 = tmp291 * tmp342
    tmp352 = tmp350 + tmp351
    tmp353 = tmp295 * tmp345
    tmp354 = tmp352 + tmp353
    tmp355 = tl_math.abs(tmp347)
    tmp356 = tmp355 > tmp26
    tmp357 = tl.where(tmp356, tmp347, tmp28)
    tmp358 = (tmp354 / tmp357)
    tmp359 = tmp303 * tmp337
    tmp360 = tmp306 * tmp339
    tmp361 = tmp359 + tmp360
    tmp362 = tmp310 * tmp342
    tmp363 = tmp361 + tmp362
    tmp364 = tmp314 * tmp345
    tmp365 = tmp363 + tmp364
    tmp366 = (tmp365 / tmp357)
    tmp367 = tmp319 * tmp337
    tmp368 = tmp322 * tmp339
    tmp369 = tmp367 + tmp368
    tmp370 = tmp326 * tmp342
    tmp371 = tmp369 + tmp370
    tmp372 = tmp330 * tmp345
    tmp373 = tmp371 + tmp372
    tmp374 = (tmp373 / tmp357)
    tmp375 = tl_math.abs(tmp214)
    tmp376 = tmp375 > tmp26
    tmp377 = tl.where(tmp376, tmp214, tmp28)
    tmp378 = (tmp191 / tmp377)
    tmp379 = tmp262 * tmp378
    tmp380 = (tmp237 / tmp377)
    tmp381 = tmp269 * tmp380
    tmp382 = tmp379 + tmp381
    tmp383 = (tmp260 / tmp377)
    tmp384 = tmp274 * tmp383
    tmp385 = tmp382 + tmp384
    tmp386 = (tmp214 / tmp377)
    tmp387 = tmp279 * tmp386
    tmp388 = tmp385 + tmp387
    tmp389 = tmp284 * tmp378
    tmp390 = tmp287 * tmp380
    tmp391 = tmp389 + tmp390
    tmp392 = tmp291 * tmp383
    tmp393 = tmp391 + tmp392
    tmp394 = tmp295 * tmp386
    tmp395 = tmp393 + tmp394
    tmp396 = tl_math.abs(tmp388)
    tmp397 = tmp396 > tmp26
    tmp398 = tl.where(tmp397, tmp388, tmp28)
    tmp399 = (tmp395 / tmp398)
    tmp400 = tmp303 * tmp378
    tmp401 = tmp306 * tmp380
    tmp402 = tmp400 + tmp401
    tmp403 = tmp310 * tmp383
    tmp404 = tmp402 + tmp403
    tmp405 = tmp314 * tmp386
    tmp406 = tmp404 + tmp405
    tmp407 = (tmp406 / tmp398)
    tmp408 = tmp319 * tmp378
    tmp409 = tmp322 * tmp380
    tmp410 = tmp408 + tmp409
    tmp411 = tmp326 * tmp383
    tmp412 = tmp410 + tmp411
    tmp413 = tmp330 * tmp386
    tmp414 = tmp412 + tmp413
    tmp415 = (tmp414 / tmp398)
    tmp416 = tmp120.to(tl.float64)
    tmp417 = tmp416 + tmp46
    tmp418 = tmp417 * tmp138
    tmp419 = tmp418 * tmp140
    tmp420 = tmp419 - tmp28
    tmp421 = tmp135 * tmp420
    tmp422 = triton_helpers.minimum(tmp124, tmp146)
    tmp423 = tmp422.to(tl.float64)
    tmp424 = tmp423 + tmp46
    tmp425 = tmp424 * tmp150
    tmp426 = tmp425 * tmp140
    tmp427 = tmp28 - tmp426
    tmp428 = tmp145 * tmp427
    tmp429 = tmp421 + tmp428
    tmp430 = tmp422 + tmp158
    tmp431 = tmp422 < 0
    tmp432 = tl.where(tmp431, tmp430, tmp422)
    tl.device_assert(((0 <= tmp432) & (tmp432 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp432 < 1760")
    tmp434 = tmp120 + tmp163
    tmp435 = tmp120 < 0
    tmp436 = tl.where(tmp435, tmp434, tmp120)
    tl.device_assert(((0 <= tmp436) & (tmp436 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp436 < 1680")
    tmp438 = tl.load(in_ptr7 + (59136000 + tmp436 + 1680*tmp432), xmask, eviction_policy='evict_last')
    tmp439 = tmp438.to(tl.float64)
    tmp440 = tmp157 * tmp439
    tmp441 = tmp429 + tmp440
    tmp442 = tmp441 + tmp174
    tmp443 = tmp417 + tmp28
    tmp444 = tmp443 * tmp138
    tmp445 = tmp444 * tmp140
    tmp446 = tmp445 - tmp28
    tmp447 = tmp135 * tmp446
    tmp448 = tmp447 + tmp428
    tmp449 = tmp448 + tmp440
    tmp450 = tmp449 + tmp174
    tmp451 = tmp424 + tmp28
    tmp452 = tmp451 * tmp150
    tmp453 = tmp452 * tmp140
    tmp454 = tmp28 - tmp453
    tmp455 = tmp145 * tmp454
    tmp456 = tmp421 + tmp455
    tmp457 = tmp456 + tmp440
    tmp458 = tmp457 + tmp174
    tmp459 = tmp193 * tmp420
    tmp460 = tmp196 * tmp427
    tmp461 = tmp459 + tmp460
    tmp462 = tmp200 * tmp439
    tmp463 = tmp461 + tmp462
    tmp464 = tmp463 + tmp205
    tmp465 = tmp193 * tmp446
    tmp466 = tmp465 + tmp460
    tmp467 = tmp466 + tmp462
    tmp468 = tmp467 + tmp205
    tmp469 = tmp196 * tmp454
    tmp470 = tmp459 + tmp469
    tmp471 = tmp470 + tmp462
    tmp472 = tmp471 + tmp205
    tmp473 = tmp216 * tmp420
    tmp474 = tmp219 * tmp427
    tmp475 = tmp473 + tmp474
    tmp476 = tmp223 * tmp439
    tmp477 = tmp475 + tmp476
    tmp478 = tmp477 + tmp228
    tmp479 = tmp216 * tmp446
    tmp480 = tmp479 + tmp474
    tmp481 = tmp480 + tmp476
    tmp482 = tmp481 + tmp228
    tmp483 = tmp219 * tmp454
    tmp484 = tmp473 + tmp483
    tmp485 = tmp484 + tmp476
    tmp486 = tmp485 + tmp228
    tmp487 = tmp239 * tmp420
    tmp488 = tmp242 * tmp427
    tmp489 = tmp487 + tmp488
    tmp490 = tmp246 * tmp439
    tmp491 = tmp489 + tmp490
    tmp492 = tmp491 + tmp251
    tmp493 = tmp239 * tmp446
    tmp494 = tmp493 + tmp488
    tmp495 = tmp494 + tmp490
    tmp496 = tmp495 + tmp251
    tmp497 = tmp242 * tmp454
    tmp498 = tmp487 + tmp497
    tmp499 = tmp498 + tmp490
    tmp500 = tmp499 + tmp251
    tl.store(out_ptr3 + (x0), tmp88, xmask)
    tl.store(out_ptr4 + (x0), tmp91, xmask)
    tl.store(in_out_ptr0 + (x0), tmp113, xmask)
    tl.store(out_ptr5 + (x0), tmp120, xmask)
    tl.store(out_ptr6 + (x0), tmp91, xmask)
    tl.store(out_ptr9 + (x0), tmp88, xmask)
    tl.store(out_ptr12 + (x0), tmp124, xmask)
    tl.store(in_out_ptr1 + (x0), tmp127, xmask)
    tl.store(in_out_ptr2 + (x0), tmp130, xmask)
    tl.store(out_ptr13 + (x0), tmp120, xmask)
    tl.store(out_ptr16 + (x0), tmp124, xmask)
    tl.store(in_out_ptr3 + (x0), tmp133, xmask)
    tl.store(out_ptr30 + (x0), tmp301, xmask)
    tl.store(out_ptr31 + (x0), tmp317, xmask)
    tl.store(out_ptr32 + (x0), tmp333, xmask)
    tl.store(out_ptr34 + (x0), tmp358, xmask)
    tl.store(out_ptr35 + (x0), tmp366, xmask)
    tl.store(out_ptr36 + (x0), tmp374, xmask)
    tl.store(out_ptr38 + (x0), tmp399, xmask)
    tl.store(out_ptr39 + (x0), tmp407, xmask)
    tl.store(out_ptr40 + (x0), tmp415, xmask)
    tl.store(out_ptr41 + (x0), tmp442, xmask)
    tl.store(out_ptr42 + (x0), tmp450, xmask)
    tl.store(out_ptr43 + (x0), tmp458, xmask)
    tl.store(out_ptr44 + (x0), tmp464, xmask)
    tl.store(out_ptr45 + (x0), tmp468, xmask)
    tl.store(out_ptr46 + (x0), tmp472, xmask)
    tl.store(out_ptr47 + (x0), tmp478, xmask)
    tl.store(out_ptr48 + (x0), tmp482, xmask)
    tl.store(out_ptr49 + (x0), tmp486, xmask)
    tl.store(out_ptr50 + (x0), tmp492, xmask)
    tl.store(out_ptr51 + (x0), tmp496, xmask)
    tl.store(out_ptr52 + (x0), tmp500, xmask)


import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i1', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp32', 'in_ptr5': '*fp64', 'out_ptr0': '*i1', 'out_ptr1': '*i1', 'out_ptr2': '*i1', 'out_ptr3': '*i1', 'out_ptr4': '*i64', 'out_ptr5': '*i64', 'out_ptr19': '*fp64', 'out_ptr20': '*fp64', 'out_ptr21': '*fp64', 'out_ptr23': '*fp64', 'out_ptr24': '*fp64', 'out_ptr25': '*fp64', 'out_ptr27': '*fp64', 'out_ptr28': '*fp64', 'out_ptr29': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=84, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_div_floor_ge_gt_index_le_lt_mul_nan_to_num_ones_like_rsub_scalar_tensor_sub_where_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 39, 'num_reduction': 0, 'backend_hash': '29F2B9B886C58616D2BB0E915E350E62F3834460A30F937A653E082AAE8DE289', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_div_floor_ge_gt_index_le_lt_mul_nan_to_num_ones_like_rsub_scalar_tensor_sub_where_9(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr19, out_ptr20, out_ptr21, out_ptr23, out_ptr24, out_ptr25, out_ptr27, out_ptr28, out_ptr29, xnumel, XBLOCK : tl.constexpr):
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
    tmp92 = tl.load(in_ptr3 + (0))
    tmp93 = tl.broadcast_to(tmp92, [XBLOCK])
    tmp102 = tl.load(in_ptr3 + (1))
    tmp103 = tl.broadcast_to(tmp102, [XBLOCK])
    tmp114 = tl.load(in_ptr3 + (2))
    tmp115 = tl.broadcast_to(tmp114, [XBLOCK])
    tmp130 = tl.load(in_ptr3 + (3))
    tmp131 = tl.broadcast_to(tmp130, [XBLOCK])
    tmp150 = tl.load(in_ptr3 + (12))
    tmp151 = tl.broadcast_to(tmp150, [XBLOCK])
    tmp153 = tl.load(in_ptr3 + (13))
    tmp154 = tl.broadcast_to(tmp153, [XBLOCK])
    tmp157 = tl.load(in_ptr3 + (14))
    tmp158 = tl.broadcast_to(tmp157, [XBLOCK])
    tmp161 = tl.load(in_ptr3 + (15))
    tmp162 = tl.broadcast_to(tmp161, [XBLOCK])
    tmp173 = tl.load(in_ptr3 + (4))
    tmp174 = tl.broadcast_to(tmp173, [XBLOCK])
    tmp176 = tl.load(in_ptr3 + (5))
    tmp177 = tl.broadcast_to(tmp176, [XBLOCK])
    tmp180 = tl.load(in_ptr3 + (6))
    tmp181 = tl.broadcast_to(tmp180, [XBLOCK])
    tmp184 = tl.load(in_ptr3 + (7))
    tmp185 = tl.broadcast_to(tmp184, [XBLOCK])
    tmp196 = tl.load(in_ptr3 + (8))
    tmp197 = tl.broadcast_to(tmp196, [XBLOCK])
    tmp199 = tl.load(in_ptr3 + (9))
    tmp200 = tl.broadcast_to(tmp199, [XBLOCK])
    tmp203 = tl.load(in_ptr3 + (10))
    tmp204 = tl.broadcast_to(tmp203, [XBLOCK])
    tmp207 = tl.load(in_ptr3 + (11))
    tmp208 = tl.broadcast_to(tmp207, [XBLOCK])
    tmp219 = tl.load(in_ptr5 + (12))
    tmp220 = tl.broadcast_to(tmp219, [XBLOCK])
    tmp226 = tl.load(in_ptr5 + (13))
    tmp227 = tl.broadcast_to(tmp226, [XBLOCK])
    tmp231 = tl.load(in_ptr5 + (14))
    tmp232 = tl.broadcast_to(tmp231, [XBLOCK])
    tmp236 = tl.load(in_ptr5 + (15))
    tmp237 = tl.broadcast_to(tmp236, [XBLOCK])
    tmp241 = tl.load(in_ptr5 + (0))
    tmp242 = tl.broadcast_to(tmp241, [XBLOCK])
    tmp244 = tl.load(in_ptr5 + (1))
    tmp245 = tl.broadcast_to(tmp244, [XBLOCK])
    tmp248 = tl.load(in_ptr5 + (2))
    tmp249 = tl.broadcast_to(tmp248, [XBLOCK])
    tmp252 = tl.load(in_ptr5 + (3))
    tmp253 = tl.broadcast_to(tmp252, [XBLOCK])
    tmp260 = tl.load(in_ptr5 + (4))
    tmp261 = tl.broadcast_to(tmp260, [XBLOCK])
    tmp263 = tl.load(in_ptr5 + (5))
    tmp264 = tl.broadcast_to(tmp263, [XBLOCK])
    tmp267 = tl.load(in_ptr5 + (6))
    tmp268 = tl.broadcast_to(tmp267, [XBLOCK])
    tmp271 = tl.load(in_ptr5 + (7))
    tmp272 = tl.broadcast_to(tmp271, [XBLOCK])
    tmp276 = tl.load(in_ptr5 + (8))
    tmp277 = tl.broadcast_to(tmp276, [XBLOCK])
    tmp279 = tl.load(in_ptr5 + (9))
    tmp280 = tl.broadcast_to(tmp279, [XBLOCK])
    tmp283 = tl.load(in_ptr5 + (10))
    tmp284 = tl.broadcast_to(tmp283, [XBLOCK])
    tmp287 = tl.load(in_ptr5 + (11))
    tmp288 = tl.broadcast_to(tmp287, [XBLOCK])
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
    tmp94 = tmp91.to(tl.float64)
    tmp95 = tmp94 + tmp46
    tmp96 = tl.full([1], 0.0005952380952380953, tl.float64)
    tmp97 = tmp95 * tmp96
    tmp98 = tl.full([1], 2.0, tl.float64)
    tmp99 = tmp97 * tmp98
    tmp100 = tmp99 - tmp28
    tmp101 = tmp93 * tmp100
    tmp104 = tl.full([1], 1759, tl.int64)
    tmp105 = triton_helpers.minimum(tmp88, tmp104)
    tmp106 = tmp105.to(tl.float64)
    tmp107 = tmp106 + tmp46
    tmp108 = tl.full([1], 0.0005681818181818182, tl.float64)
    tmp109 = tmp107 * tmp108
    tmp110 = tmp109 * tmp98
    tmp111 = tmp28 - tmp110
    tmp112 = tmp103 * tmp111
    tmp113 = tmp101 + tmp112
    tmp116 = tl.full([XBLOCK], 1760, tl.int32)
    tmp117 = tmp105 + tmp116
    tmp118 = tmp105 < 0
    tmp119 = tl.where(tmp118, tmp117, tmp105)
    tl.device_assert(((0 <= tmp119) & (tmp119 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp119 < 1760")
    tmp121 = tl.full([XBLOCK], 1680, tl.int32)
    tmp122 = tmp91 + tmp121
    tmp123 = tmp91 < 0
    tmp124 = tl.where(tmp123, tmp122, tmp91)
    tl.device_assert(((0 <= tmp124) & (tmp124 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp124 < 1680")
    tmp126 = tl.load(in_ptr4 + (tmp124 + 1680*tmp119), xmask, eviction_policy='evict_last')
    tmp127 = tmp126.to(tl.float64)
    tmp128 = tmp115 * tmp127
    tmp129 = tmp113 + tmp128
    tmp132 = tmp131 * tmp28
    tmp133 = tmp129 + tmp132
    tmp134 = tmp95 + tmp28
    tmp135 = tmp134 * tmp96
    tmp136 = tmp135 * tmp98
    tmp137 = tmp136 - tmp28
    tmp138 = tmp93 * tmp137
    tmp139 = tmp138 + tmp112
    tmp140 = tmp139 + tmp128
    tmp141 = tmp140 + tmp132
    tmp142 = tmp107 + tmp28
    tmp143 = tmp142 * tmp108
    tmp144 = tmp143 * tmp98
    tmp145 = tmp28 - tmp144
    tmp146 = tmp103 * tmp145
    tmp147 = tmp101 + tmp146
    tmp148 = tmp147 + tmp128
    tmp149 = tmp148 + tmp132
    tmp152 = tmp151 * tmp100
    tmp155 = tmp154 * tmp111
    tmp156 = tmp152 + tmp155
    tmp159 = tmp158 * tmp127
    tmp160 = tmp156 + tmp159
    tmp163 = tmp162 * tmp28
    tmp164 = tmp160 + tmp163
    tmp165 = tmp151 * tmp137
    tmp166 = tmp165 + tmp155
    tmp167 = tmp166 + tmp159
    tmp168 = tmp167 + tmp163
    tmp169 = tmp154 * tmp145
    tmp170 = tmp152 + tmp169
    tmp171 = tmp170 + tmp159
    tmp172 = tmp171 + tmp163
    tmp175 = tmp174 * tmp100
    tmp178 = tmp177 * tmp111
    tmp179 = tmp175 + tmp178
    tmp182 = tmp181 * tmp127
    tmp183 = tmp179 + tmp182
    tmp186 = tmp185 * tmp28
    tmp187 = tmp183 + tmp186
    tmp188 = tmp174 * tmp137
    tmp189 = tmp188 + tmp178
    tmp190 = tmp189 + tmp182
    tmp191 = tmp190 + tmp186
    tmp192 = tmp177 * tmp145
    tmp193 = tmp175 + tmp192
    tmp194 = tmp193 + tmp182
    tmp195 = tmp194 + tmp186
    tmp198 = tmp197 * tmp100
    tmp201 = tmp200 * tmp111
    tmp202 = tmp198 + tmp201
    tmp205 = tmp204 * tmp127
    tmp206 = tmp202 + tmp205
    tmp209 = tmp208 * tmp28
    tmp210 = tmp206 + tmp209
    tmp211 = tmp197 * tmp137
    tmp212 = tmp211 + tmp201
    tmp213 = tmp212 + tmp205
    tmp214 = tmp213 + tmp209
    tmp215 = tmp200 * tmp145
    tmp216 = tmp198 + tmp215
    tmp217 = tmp216 + tmp205
    tmp218 = tmp217 + tmp209
    tmp221 = tl_math.abs(tmp164)
    tmp222 = tmp221 > tmp26
    tmp223 = tl.where(tmp222, tmp164, tmp28)
    tmp224 = (tmp133 / tmp223)
    tmp225 = tmp220 * tmp224
    tmp228 = (tmp187 / tmp223)
    tmp229 = tmp227 * tmp228
    tmp230 = tmp225 + tmp229
    tmp233 = (tmp210 / tmp223)
    tmp234 = tmp232 * tmp233
    tmp235 = tmp230 + tmp234
    tmp238 = (tmp164 / tmp223)
    tmp239 = tmp237 * tmp238
    tmp240 = tmp235 + tmp239
    tmp243 = tmp242 * tmp224
    tmp246 = tmp245 * tmp228
    tmp247 = tmp243 + tmp246
    tmp250 = tmp249 * tmp233
    tmp251 = tmp247 + tmp250
    tmp254 = tmp253 * tmp238
    tmp255 = tmp251 + tmp254
    tmp256 = tl_math.abs(tmp240)
    tmp257 = tmp256 > tmp26
    tmp258 = tl.where(tmp257, tmp240, tmp28)
    tmp259 = (tmp255 / tmp258)
    tmp262 = tmp261 * tmp224
    tmp265 = tmp264 * tmp228
    tmp266 = tmp262 + tmp265
    tmp269 = tmp268 * tmp233
    tmp270 = tmp266 + tmp269
    tmp273 = tmp272 * tmp238
    tmp274 = tmp270 + tmp273
    tmp275 = (tmp274 / tmp258)
    tmp278 = tmp277 * tmp224
    tmp281 = tmp280 * tmp228
    tmp282 = tmp278 + tmp281
    tmp285 = tmp284 * tmp233
    tmp286 = tmp282 + tmp285
    tmp289 = tmp288 * tmp238
    tmp290 = tmp286 + tmp289
    tmp291 = (tmp290 / tmp258)
    tmp292 = tl_math.abs(tmp168)
    tmp293 = tmp292 > tmp26
    tmp294 = tl.where(tmp293, tmp168, tmp28)
    tmp295 = (tmp141 / tmp294)
    tmp296 = tmp220 * tmp295
    tmp297 = (tmp191 / tmp294)
    tmp298 = tmp227 * tmp297
    tmp299 = tmp296 + tmp298
    tmp300 = (tmp214 / tmp294)
    tmp301 = tmp232 * tmp300
    tmp302 = tmp299 + tmp301
    tmp303 = (tmp168 / tmp294)
    tmp304 = tmp237 * tmp303
    tmp305 = tmp302 + tmp304
    tmp306 = tmp242 * tmp295
    tmp307 = tmp245 * tmp297
    tmp308 = tmp306 + tmp307
    tmp309 = tmp249 * tmp300
    tmp310 = tmp308 + tmp309
    tmp311 = tmp253 * tmp303
    tmp312 = tmp310 + tmp311
    tmp313 = tl_math.abs(tmp305)
    tmp314 = tmp313 > tmp26
    tmp315 = tl.where(tmp314, tmp305, tmp28)
    tmp316 = (tmp312 / tmp315)
    tmp317 = tmp261 * tmp295
    tmp318 = tmp264 * tmp297
    tmp319 = tmp317 + tmp318
    tmp320 = tmp268 * tmp300
    tmp321 = tmp319 + tmp320
    tmp322 = tmp272 * tmp303
    tmp323 = tmp321 + tmp322
    tmp324 = (tmp323 / tmp315)
    tmp325 = tmp277 * tmp295
    tmp326 = tmp280 * tmp297
    tmp327 = tmp325 + tmp326
    tmp328 = tmp284 * tmp300
    tmp329 = tmp327 + tmp328
    tmp330 = tmp288 * tmp303
    tmp331 = tmp329 + tmp330
    tmp332 = (tmp331 / tmp315)
    tmp333 = tl_math.abs(tmp172)
    tmp334 = tmp333 > tmp26
    tmp335 = tl.where(tmp334, tmp172, tmp28)
    tmp336 = (tmp149 / tmp335)
    tmp337 = tmp220 * tmp336
    tmp338 = (tmp195 / tmp335)
    tmp339 = tmp227 * tmp338
    tmp340 = tmp337 + tmp339
    tmp341 = (tmp218 / tmp335)
    tmp342 = tmp232 * tmp341
    tmp343 = tmp340 + tmp342
    tmp344 = (tmp172 / tmp335)
    tmp345 = tmp237 * tmp344
    tmp346 = tmp343 + tmp345
    tmp347 = tmp242 * tmp336
    tmp348 = tmp245 * tmp338
    tmp349 = tmp347 + tmp348
    tmp350 = tmp249 * tmp341
    tmp351 = tmp349 + tmp350
    tmp352 = tmp253 * tmp344
    tmp353 = tmp351 + tmp352
    tmp354 = tl_math.abs(tmp346)
    tmp355 = tmp354 > tmp26
    tmp356 = tl.where(tmp355, tmp346, tmp28)
    tmp357 = (tmp353 / tmp356)
    tmp358 = tmp261 * tmp336
    tmp359 = tmp264 * tmp338
    tmp360 = tmp358 + tmp359
    tmp361 = tmp268 * tmp341
    tmp362 = tmp360 + tmp361
    tmp363 = tmp272 * tmp344
    tmp364 = tmp362 + tmp363
    tmp365 = (tmp364 / tmp356)
    tmp366 = tmp277 * tmp336
    tmp367 = tmp280 * tmp338
    tmp368 = tmp366 + tmp367
    tmp369 = tmp284 * tmp341
    tmp370 = tmp368 + tmp369
    tmp371 = tmp288 * tmp344
    tmp372 = tmp370 + tmp371
    tmp373 = (tmp372 / tmp356)
    tl.store(out_ptr0 + (x0), tmp45, xmask)
    tl.store(out_ptr1 + (x0), tmp69, xmask)
    tl.store(out_ptr2 + (x0), tmp85, xmask)
    tl.store(out_ptr3 + (x0), tmp87, xmask)
    tl.store(out_ptr4 + (x0), tmp88, xmask)
    tl.store(out_ptr5 + (x0), tmp91, xmask)
    tl.store(out_ptr19 + (x0), tmp259, xmask)
    tl.store(out_ptr20 + (x0), tmp275, xmask)
    tl.store(out_ptr21 + (x0), tmp291, xmask)
    tl.store(out_ptr23 + (x0), tmp316, xmask)
    tl.store(out_ptr24 + (x0), tmp324, xmask)
    tl.store(out_ptr25 + (x0), tmp332, xmask)
    tl.store(out_ptr27 + (x0), tmp357, xmask)
    tl.store(out_ptr28 + (x0), tmp365, xmask)
    tl.store(out_ptr29 + (x0), tmp373, xmask)

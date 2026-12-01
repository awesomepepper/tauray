
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_out_ptr1': '*i1', 'in_out_ptr2': '*i1', 'in_out_ptr3': '*fp32', 'in_out_ptr4': '*fp32', 'in_out_ptr5': '*fp32', 'in_out_ptr6': '*fp32', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*i64', 'in_ptr5': '*i64', 'in_ptr6': '*fp32', 'in_ptr7': '*fp64', 'in_ptr8': '*fp64', 'in_ptr9': '*fp64', 'in_ptr10': '*i32', 'in_ptr11': '*i64', 'in_ptr12': '*i64', 'in_ptr13': '*i64', 'in_ptr14': '*i64', 'in_ptr15': '*fp32', 'in_ptr16': '*i64', 'in_ptr17': '*i64', 'in_ptr18': '*fp64', 'in_ptr19': '*fp64', 'in_ptr20': '*fp64', 'in_ptr21': '*fp32', 'in_ptr22': '*i64', 'in_ptr23': '*i64', 'in_ptr24': '*i1', 'in_ptr25': '*fp32', 'in_ptr26': '*fp32', 'in_ptr27': '*fp64', 'in_ptr28': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=84, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]], (24,): [['tt.divisibility', 16]], (25,): [['tt.divisibility', 16]], (26,): [['tt.divisibility', 16]], (27,): [['tt.divisibility', 16]], (28,): [['tt.divisibility', 16]], (29,): [['tt.divisibility', 16]], (30,): [['tt.divisibility', 16]], (31,): [['tt.divisibility', 16]], (32,): [['tt.divisibility', 16]], (33,): [['tt.divisibility', 16]], (34,): [['tt.divisibility', 16]], (35,): [['tt.divisibility', 16]], (36,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_abs_all_bitwise_and_clamp_clamp_min_div_eq_exp_ge_gt_index_le_linalg_vector_norm_lt_maximum_mul_ne_neg_rsub_scalar_tensor_sub_sum_where_12', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1', 'in_out_ptr2', 'in_out_ptr3', 'in_out_ptr4', 'in_out_ptr5', 'in_out_ptr6'], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 48, 'num_reduction': 0, 'backend_hash': '29F2B9B886C58616D2BB0E915E350E62F3834460A30F937A653E082AAE8DE289', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_abs_all_bitwise_and_clamp_clamp_min_div_eq_exp_ge_gt_index_le_linalg_vector_norm_lt_maximum_mul_ne_neg_rsub_scalar_tensor_sub_sum_where_12(in_out_ptr0, in_out_ptr1, in_out_ptr2, in_out_ptr3, in_out_ptr4, in_out_ptr5, in_out_ptr6, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, in_ptr15, in_ptr16, in_ptr17, in_ptr18, in_ptr19, in_ptr20, in_ptr21, in_ptr22, in_ptr23, in_ptr24, in_ptr25, in_ptr26, in_ptr27, in_ptr28, xnumel, XBLOCK : tl.constexpr):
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
    tmp29 = tl.load(in_ptr3 + (x0), xmask)
    tmp34 = tl.load(in_ptr3 + (184800 + x0), xmask)
    tmp40 = tl.load(in_ptr3 + (369600 + x0), xmask)
    tmp46 = tl.load(in_ptr4 + (x0), xmask)
    tmp54 = tl.load(in_ptr5 + (x0), xmask)
    tmp72 = tl.load(in_ptr7 + (x0), xmask)
    tmp81 = tl.load(in_ptr7 + (184800 + x0), xmask)
    tmp90 = tl.load(in_ptr7 + (369600 + x0), xmask)
    tmp101 = tl.load(in_ptr8 + (x0), xmask)
    tmp104 = tl.load(in_ptr8 + (184800 + x0), xmask)
    tmp108 = tl.load(in_ptr8 + (369600 + x0), xmask)
    tmp113 = tl.load(in_ptr9 + (x0), xmask)
    tmp116 = tl.load(in_ptr9 + (184800 + x0), xmask)
    tmp120 = tl.load(in_ptr9 + (369600 + x0), xmask)
    tmp138 = tl.load(in_out_ptr0 + (x0), xmask).to(tl.int1)
    tmp149 = tl.load(in_ptr11 + (x0), xmask)
    tmp154 = tl.load(in_ptr12 + (x0), xmask)
    tmp173 = tl.load(in_ptr13 + (x0), xmask)
    tmp179 = tl.load(in_ptr14 + (x0), xmask)
    tmp191 = tl.load(in_ptr16 + (x0), xmask)
    tmp197 = tl.load(in_ptr17 + (x0), xmask)
    tmp211 = tl.load(in_ptr18 + (x0), xmask)
    tmp219 = tl.load(in_ptr18 + (184800 + x0), xmask)
    tmp228 = tl.load(in_ptr18 + (369600 + x0), xmask)
    tmp273 = tl.load(in_ptr19 + (x0), xmask)
    tmp276 = tl.load(in_ptr19 + (184800 + x0), xmask)
    tmp280 = tl.load(in_ptr19 + (369600 + x0), xmask)
    tmp285 = tl.load(in_ptr20 + (x0), xmask)
    tmp288 = tl.load(in_ptr20 + (184800 + x0), xmask)
    tmp292 = tl.load(in_ptr20 + (369600 + x0), xmask)
    tmp310 = tl.load(in_out_ptr1 + (x0), xmask).to(tl.int1)
    tmp332 = tl.load(in_out_ptr2 + (x0), xmask).to(tl.int1)
    tmp372 = tl.load(in_ptr22 + (x0), xmask)
    tmp378 = tl.load(in_ptr23 + (x0), xmask)
    tmp451 = tl.load(in_ptr24 + (x0), xmask).to(tl.int1)
    tmp460 = tl.load(in_ptr25 + (x0), xmask)
    tmp464 = tl.load(in_ptr26 + (x0), xmask)
    tmp465 = tl.load(in_ptr27 + (x0), xmask)
    tmp493 = tl.load(in_ptr28 + (x0), xmask)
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
    tmp30 = tmp29.to(tl.float32)
    tmp31 = tmp28 - tmp30
    tmp32 = tmp31 * tmp31
    tmp33 = tmp5.to(tl.float32)
    tmp35 = tmp34.to(tl.float32)
    tmp36 = tmp33 - tmp35
    tmp37 = tmp36 * tmp36
    tmp38 = tmp32 + tmp37
    tmp39 = tmp10.to(tl.float32)
    tmp41 = tmp40.to(tl.float32)
    tmp42 = tmp39 - tmp41
    tmp43 = tmp42 * tmp42
    tmp44 = tmp38 + tmp43
    tmp45 = libdevice.sqrt(tmp44)
    tmp47 = tl.full([1], 1759, tl.int64)
    tmp48 = triton_helpers.minimum(tmp46, tmp47)
    tmp49 = tl.full([XBLOCK], 1760, tl.int32)
    tmp50 = tmp48 + tmp49
    tmp51 = tmp48 < 0
    tmp52 = tl.where(tmp51, tmp50, tmp48)
    tl.device_assert(((0 <= tmp52) & (tmp52 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp52 < 1760")
    tmp55 = tl.full([XBLOCK], 1680, tl.int32)
    tmp56 = tmp54 + tmp55
    tmp57 = tmp54 < 0
    tmp58 = tl.where(tmp57, tmp56, tmp54)
    tl.device_assert(((0 <= tmp58) & (tmp58 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp58 < 1680")
    tmp60 = tl.load(in_ptr6 + (tmp58 + 1680*tmp52), xmask, eviction_policy='evict_last')
    tmp61 = tmp60 == tmp60
    tmp62 = tl_math.abs(tmp60)
    tmp63 = float("inf")
    tmp64 = tmp62 != tmp63
    tmp65 = tmp61 & tmp64
    tmp66 = 0.0
    tmp67 = tmp60 >= tmp66
    tmp68 = tmp65 & tmp67
    tmp69 = 1.0
    tmp70 = tmp60 < tmp69
    tmp71 = tmp68 & tmp70
    tmp73 = tmp72 == tmp72
    tmp74 = tl_math.abs(tmp72)
    tmp75 = tl.full([1], float("inf"), tl.float64)
    tmp76 = tmp74 != tmp75
    tmp77 = tmp73 & tmp76
    tmp78 = tmp77 == 0
    tmp79 = tmp78.to(tl.int64)
    tmp80 = (tmp79 != 0)
    tmp82 = tmp81 == tmp81
    tmp83 = tl_math.abs(tmp81)
    tmp84 = tmp83 != tmp75
    tmp85 = tmp82 & tmp84
    tmp86 = tmp85 == 0
    tmp87 = tmp86.to(tl.int64)
    tmp88 = (tmp87 != 0)
    tmp89 = tmp80 | tmp88
    tmp91 = tmp90 == tmp90
    tmp92 = tl_math.abs(tmp90)
    tmp93 = tmp92 != tmp75
    tmp94 = tmp91 & tmp93
    tmp95 = tmp94 == 0
    tmp96 = tmp95.to(tl.int64)
    tmp97 = (tmp96 != 0)
    tmp98 = tmp89 | tmp97
    tmp99 = tmp98 == 0
    tmp100 = tmp71 & tmp99
    tmp102 = tmp101 - tmp72
    tmp103 = tmp102 * tmp102
    tmp105 = tmp104 - tmp81
    tmp106 = tmp105 * tmp105
    tmp107 = tmp103 + tmp106
    tmp109 = tmp108 - tmp90
    tmp110 = tmp109 * tmp109
    tmp111 = tmp107 + tmp110
    tmp112 = libdevice.sqrt(tmp111)
    tmp114 = tmp113 - tmp72
    tmp115 = tmp114 * tmp114
    tmp117 = tmp116 - tmp81
    tmp118 = tmp117 * tmp117
    tmp119 = tmp115 + tmp118
    tmp121 = tmp120 - tmp90
    tmp122 = tmp121 * tmp121
    tmp123 = tmp119 + tmp122
    tmp124 = libdevice.sqrt(tmp123)
    tmp125 = triton_helpers.maximum(tmp112, tmp124)
    tmp126 = tmp72.to(tl.float32)
    tmp127 = tmp126 - tmp30
    tmp128 = tmp127 * tmp127
    tmp129 = tmp81.to(tl.float32)
    tmp130 = tmp129 - tmp35
    tmp131 = tmp130 * tmp130
    tmp132 = tmp128 + tmp131
    tmp133 = tmp90.to(tl.float32)
    tmp134 = tmp133 - tmp41
    tmp135 = tmp134 * tmp134
    tmp136 = tmp132 + tmp135
    tmp137 = libdevice.sqrt(tmp136)
    tmp139 = tmp125 == tmp125
    tmp140 = tl_math.abs(tmp125)
    tmp141 = tmp140 != tmp75
    tmp142 = tmp139 & tmp141
    tmp143 = tmp100 & tmp142
    tmp144 = tl.full([1], 1e-10, tl.float64)
    tmp145 = tmp125 > tmp144
    tmp146 = tmp143 & tmp145
    tmp147 = tmp138 & tmp146
    tmp148 = tl.load(in_ptr10 + (2*tmp58 + 3360*tmp52), xmask, eviction_policy='evict_last')
    tmp150 = tmp149 + tmp49
    tmp151 = tmp149 < 0
    tmp152 = tl.where(tmp151, tmp150, tmp149)
    tl.device_assert(((0 <= tmp152) & (tmp152 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp152 < 1760")
    tmp155 = tmp154 + tmp55
    tmp156 = tmp154 < 0
    tmp157 = tl.where(tmp156, tmp155, tmp154)
    tl.device_assert(((0 <= tmp157) & (tmp157 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp157 < 1680")
    tmp159 = tl.load(in_ptr10 + (59136000 + 2*tmp157 + 3360*tmp152), xmask, eviction_policy='evict_last')
    tmp160 = tmp148 == tmp159
    tmp161 = tmp160 == 0
    tmp162 = tmp161.to(tl.int64)
    tmp163 = (tmp162 != 0)
    tmp164 = tl.load(in_ptr10 + (1 + 2*tmp58 + 3360*tmp52), xmask, eviction_policy='evict_last')
    tmp165 = tl.load(in_ptr10 + (59136001 + 2*tmp157 + 3360*tmp152), xmask, eviction_policy='evict_last')
    tmp166 = tmp164 == tmp165
    tmp167 = tmp166 == 0
    tmp168 = tmp167.to(tl.int64)
    tmp169 = (tmp168 != 0)
    tmp170 = tmp163 | tmp169
    tmp171 = tmp170 == 0
    tmp172 = tmp147 & tmp171
    tmp174 = triton_helpers.minimum(tmp173, tmp47)
    tmp175 = tmp174 + tmp49
    tmp176 = tmp174 < 0
    tmp177 = tl.where(tmp176, tmp175, tmp174)
    tl.device_assert(((0 <= tmp177) & (tmp177 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp177 < 1760")
    tmp180 = tmp179 + tmp55
    tmp181 = tmp179 < 0
    tmp182 = tl.where(tmp181, tmp180, tmp179)
    tl.device_assert(((0 <= tmp182) & (tmp182 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp182 < 1680")
    tmp184 = tl.load(in_ptr15 + (1 + 4*tmp182 + 6720*tmp177), xmask, eviction_policy='evict_last')
    tmp185 = tl.load(in_ptr15 + (59136001 + 4*tmp157 + 6720*tmp152), xmask, eviction_policy='evict_last')
    tmp186 = tmp184 - tmp185
    tmp187 = tl_math.abs(tmp186)
    tmp188 = tl.load(in_ptr15 + (1 + 4*tmp58 + 6720*tmp52), xmask, eviction_policy='evict_last')
    tmp189 = tmp188 - tmp185
    tmp190 = tl_math.abs(tmp189)
    tmp192 = triton_helpers.minimum(tmp191, tmp47)
    tmp193 = tmp192 + tmp49
    tmp194 = tmp192 < 0
    tmp195 = tl.where(tmp194, tmp193, tmp192)
    tl.device_assert(((0 <= tmp195) & (tmp195 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp195 < 1760")
    tmp198 = tmp197 + tmp55
    tmp199 = tmp197 < 0
    tmp200 = tl.where(tmp199, tmp198, tmp197)
    tl.device_assert(((0 <= tmp200) & (tmp200 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp200 < 1680")
    tmp202 = tl.load(in_ptr6 + (tmp200 + 1680*tmp195), xmask, eviction_policy='evict_last')
    tmp203 = tmp202 == tmp202
    tmp204 = tl_math.abs(tmp202)
    tmp205 = tmp204 != tmp63
    tmp206 = tmp203 & tmp205
    tmp207 = tmp202 >= tmp66
    tmp208 = tmp206 & tmp207
    tmp209 = tmp202 < tmp69
    tmp210 = tmp208 & tmp209
    tmp212 = tmp211 == tmp211
    tmp213 = tl_math.abs(tmp211)
    tmp214 = tmp213 != tmp75
    tmp215 = tmp212 & tmp214
    tmp216 = tmp215 == 0
    tmp217 = tmp216.to(tl.int64)
    tmp218 = (tmp217 != 0)
    tmp220 = tmp219 == tmp219
    tmp221 = tl_math.abs(tmp219)
    tmp222 = tmp221 != tmp75
    tmp223 = tmp220 & tmp222
    tmp224 = tmp223 == 0
    tmp225 = tmp224.to(tl.int64)
    tmp226 = (tmp225 != 0)
    tmp227 = tmp218 | tmp226
    tmp229 = tmp228 == tmp228
    tmp230 = tl_math.abs(tmp228)
    tmp231 = tmp230 != tmp75
    tmp232 = tmp229 & tmp231
    tmp233 = tmp232 == 0
    tmp234 = tmp233.to(tl.int64)
    tmp235 = (tmp234 != 0)
    tmp236 = tmp227 | tmp235
    tmp237 = tmp236 == 0
    tmp238 = tmp210 & tmp237
    tmp239 = tl.load(in_ptr6 + (tmp182 + 1680*tmp177), xmask, eviction_policy='evict_last')
    tmp240 = tmp239 == tmp239
    tmp241 = tl_math.abs(tmp239)
    tmp242 = tmp241 != tmp63
    tmp243 = tmp240 & tmp242
    tmp244 = tmp239 >= tmp66
    tmp245 = tmp243 & tmp244
    tmp246 = tmp239 < tmp69
    tmp247 = tmp245 & tmp246
    tmp248 = tmp1 == tmp1
    tmp249 = tl_math.abs(tmp1)
    tmp250 = tmp249 != tmp75
    tmp251 = tmp248 & tmp250
    tmp252 = tmp251 == 0
    tmp253 = tmp252.to(tl.int64)
    tmp254 = (tmp253 != 0)
    tmp255 = tmp5 == tmp5
    tmp256 = tl_math.abs(tmp5)
    tmp257 = tmp256 != tmp75
    tmp258 = tmp255 & tmp257
    tmp259 = tmp258 == 0
    tmp260 = tmp259.to(tl.int64)
    tmp261 = (tmp260 != 0)
    tmp262 = tmp254 | tmp261
    tmp263 = tmp10 == tmp10
    tmp264 = tl_math.abs(tmp10)
    tmp265 = tmp264 != tmp75
    tmp266 = tmp263 & tmp265
    tmp267 = tmp266 == 0
    tmp268 = tmp267.to(tl.int64)
    tmp269 = (tmp268 != 0)
    tmp270 = tmp262 | tmp269
    tmp271 = tmp270 == 0
    tmp272 = tmp247 & tmp271
    tmp274 = tmp273 - tmp211
    tmp275 = tmp274 * tmp274
    tmp277 = tmp276 - tmp219
    tmp278 = tmp277 * tmp277
    tmp279 = tmp275 + tmp278
    tmp281 = tmp280 - tmp228
    tmp282 = tmp281 * tmp281
    tmp283 = tmp279 + tmp282
    tmp284 = libdevice.sqrt(tmp283)
    tmp286 = tmp285 - tmp211
    tmp287 = tmp286 * tmp286
    tmp289 = tmp288 - tmp219
    tmp290 = tmp289 * tmp289
    tmp291 = tmp287 + tmp290
    tmp293 = tmp292 - tmp228
    tmp294 = tmp293 * tmp293
    tmp295 = tmp291 + tmp294
    tmp296 = libdevice.sqrt(tmp295)
    tmp297 = triton_helpers.maximum(tmp284, tmp296)
    tmp298 = tmp211.to(tl.float32)
    tmp299 = tmp298 - tmp30
    tmp300 = tmp299 * tmp299
    tmp301 = tmp219.to(tl.float32)
    tmp302 = tmp301 - tmp35
    tmp303 = tmp302 * tmp302
    tmp304 = tmp300 + tmp303
    tmp305 = tmp228.to(tl.float32)
    tmp306 = tmp305 - tmp41
    tmp307 = tmp306 * tmp306
    tmp308 = tmp304 + tmp307
    tmp309 = libdevice.sqrt(tmp308)
    tmp311 = tmp297 == tmp297
    tmp312 = tl_math.abs(tmp297)
    tmp313 = tmp312 != tmp75
    tmp314 = tmp311 & tmp313
    tmp315 = tmp238 & tmp314
    tmp316 = tmp297 > tmp144
    tmp317 = tmp315 & tmp316
    tmp318 = tmp310 & tmp317
    tmp319 = tl.load(in_ptr10 + (2*tmp200 + 3360*tmp195), xmask, eviction_policy='evict_last')
    tmp320 = tmp319 == tmp159
    tmp321 = tmp320 == 0
    tmp322 = tmp321.to(tl.int64)
    tmp323 = (tmp322 != 0)
    tmp324 = tl.load(in_ptr10 + (1 + 2*tmp200 + 3360*tmp195), xmask, eviction_policy='evict_last')
    tmp325 = tmp324 == tmp165
    tmp326 = tmp325 == 0
    tmp327 = tmp326.to(tl.int64)
    tmp328 = (tmp327 != 0)
    tmp329 = tmp323 | tmp328
    tmp330 = tmp329 == 0
    tmp331 = tmp318 & tmp330
    tmp333 = tmp27 == tmp27
    tmp334 = tl_math.abs(tmp27)
    tmp335 = tmp334 != tmp75
    tmp336 = tmp333 & tmp335
    tmp337 = tmp272 & tmp336
    tmp338 = tmp27 > tmp144
    tmp339 = tmp337 & tmp338
    tmp340 = tmp332 & tmp339
    tmp341 = tl.load(in_ptr10 + (2*tmp182 + 3360*tmp177), xmask, eviction_policy='evict_last')
    tmp342 = tmp341 == tmp159
    tmp343 = tmp342 == 0
    tmp344 = tmp343.to(tl.int64)
    tmp345 = (tmp344 != 0)
    tmp346 = tl.load(in_ptr10 + (1 + 2*tmp182 + 3360*tmp177), xmask, eviction_policy='evict_last')
    tmp347 = tmp346 == tmp165
    tmp348 = tmp347 == 0
    tmp349 = tmp348.to(tl.int64)
    tmp350 = (tmp349 != 0)
    tmp351 = tmp345 | tmp350
    tmp352 = tmp351 == 0
    tmp353 = tmp340 & tmp352
    tmp354 = tl.load(in_ptr21 + (3*tmp182 + 5040*tmp177), xmask, eviction_policy='evict_last')
    tmp355 = tmp354 * tmp354
    tmp356 = tl.load(in_ptr21 + (1 + 3*tmp182 + 5040*tmp177), xmask, eviction_policy='evict_last')
    tmp357 = tmp356 * tmp356
    tmp358 = tmp355 + tmp357
    tmp359 = tl.load(in_ptr21 + (2 + 3*tmp182 + 5040*tmp177), xmask, eviction_policy='evict_last')
    tmp360 = tmp359 * tmp359
    tmp361 = tmp358 + tmp360
    tmp362 = libdevice.sqrt(tmp361)
    tmp363 = tl.load(in_ptr21 + (3*tmp58 + 5040*tmp52), xmask, eviction_policy='evict_last')
    tmp364 = tmp363 * tmp363
    tmp365 = tl.load(in_ptr21 + (1 + 3*tmp58 + 5040*tmp52), xmask, eviction_policy='evict_last')
    tmp366 = tmp365 * tmp365
    tmp367 = tmp364 + tmp366
    tmp368 = tl.load(in_ptr21 + (2 + 3*tmp58 + 5040*tmp52), xmask, eviction_policy='evict_last')
    tmp369 = tmp368 * tmp368
    tmp370 = tmp367 + tmp369
    tmp371 = libdevice.sqrt(tmp370)
    tmp373 = triton_helpers.minimum(tmp372, tmp47)
    tmp374 = tmp373 + tmp49
    tmp375 = tmp373 < 0
    tmp376 = tl.where(tmp375, tmp374, tmp373)
    tl.device_assert(((0 <= tmp376) & (tmp376 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp376 < 1760")
    tmp379 = tmp378 + tmp55
    tmp380 = tmp378 < 0
    tmp381 = tl.where(tmp380, tmp379, tmp378)
    tl.device_assert(((0 <= tmp381) & (tmp381 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp381 < 1680")
    tmp383 = tl.load(in_ptr21 + (3*tmp381 + 5040*tmp376), xmask, eviction_policy='evict_last')
    tmp384 = tmp383 * tmp383
    tmp385 = tl.load(in_ptr21 + (1 + 3*tmp381 + 5040*tmp376), xmask, eviction_policy='evict_last')
    tmp386 = tmp385 * tmp385
    tmp387 = tmp384 + tmp386
    tmp388 = tl.load(in_ptr21 + (2 + 3*tmp381 + 5040*tmp376), xmask, eviction_policy='evict_last')
    tmp389 = tmp388 * tmp388
    tmp390 = tmp387 + tmp389
    tmp391 = libdevice.sqrt(tmp390)
    tmp392 = tl.load(in_ptr21 + (3*tmp200 + 5040*tmp195), xmask, eviction_policy='evict_last')
    tmp393 = tmp392 * tmp392
    tmp394 = tl.load(in_ptr21 + (1 + 3*tmp200 + 5040*tmp195), xmask, eviction_policy='evict_last')
    tmp395 = tmp394 * tmp394
    tmp396 = tmp393 + tmp395
    tmp397 = tl.load(in_ptr21 + (2 + 3*tmp200 + 5040*tmp195), xmask, eviction_policy='evict_last')
    tmp398 = tmp397 * tmp397
    tmp399 = tmp396 + tmp398
    tmp400 = libdevice.sqrt(tmp399)
    tmp401 = tl.load(in_ptr21 + (59136000 + 3*tmp157 + 5040*tmp152), xmask, eviction_policy='evict_last')
    tmp402 = tmp401 * tmp401
    tmp403 = tl.load(in_ptr21 + (59136001 + 3*tmp157 + 5040*tmp152), xmask, eviction_policy='evict_last')
    tmp404 = tmp403 * tmp403
    tmp405 = tmp402 + tmp404
    tmp406 = tl.load(in_ptr21 + (59136002 + 3*tmp157 + 5040*tmp152), xmask, eviction_policy='evict_last')
    tmp407 = tmp406 * tmp406
    tmp408 = tmp405 + tmp407
    tmp409 = libdevice.sqrt(tmp408)
    tmp410 = 1e-12
    tmp411 = triton_helpers.maximum(tmp409, tmp410)
    tmp412 = (tmp401 / tmp411)
    tmp413 = triton_helpers.maximum(tmp391, tmp410)
    tmp414 = (tmp383 / tmp413)
    tmp415 = tmp412 * tmp414
    tmp416 = (tmp403 / tmp411)
    tmp417 = (tmp385 / tmp413)
    tmp418 = tmp416 * tmp417
    tmp419 = tmp415 + tmp418
    tmp420 = (tmp406 / tmp411)
    tmp421 = (tmp388 / tmp413)
    tmp422 = tmp420 * tmp421
    tmp423 = tmp419 + tmp422
    tmp424 = triton_helpers.maximum(tmp400, tmp410)
    tmp425 = (tmp392 / tmp424)
    tmp426 = tmp412 * tmp425
    tmp427 = (tmp394 / tmp424)
    tmp428 = tmp416 * tmp427
    tmp429 = tmp426 + tmp428
    tmp430 = (tmp397 / tmp424)
    tmp431 = tmp420 * tmp430
    tmp432 = tmp429 + tmp431
    tmp433 = triton_helpers.maximum(tmp362, tmp410)
    tmp434 = (tmp354 / tmp433)
    tmp435 = tmp412 * tmp434
    tmp436 = (tmp356 / tmp433)
    tmp437 = tmp416 * tmp436
    tmp438 = tmp435 + tmp437
    tmp439 = (tmp359 / tmp433)
    tmp440 = tmp420 * tmp439
    tmp441 = tmp438 + tmp440
    tmp442 = triton_helpers.maximum(tmp371, tmp410)
    tmp443 = (tmp363 / tmp442)
    tmp444 = tmp412 * tmp443
    tmp445 = (tmp365 / tmp442)
    tmp446 = tmp416 * tmp445
    tmp447 = tmp444 + tmp446
    tmp448 = (tmp368 / tmp442)
    tmp449 = tmp420 * tmp448
    tmp450 = tmp447 + tmp449
    tmp452 = 1e-08
    tmp453 = tmp409 > tmp452
    tmp454 = tmp451 & tmp453
    tmp455 = tmp391 > tmp452
    tmp456 = tmp454 & tmp455
    tmp457 = 0.95
    tmp458 = tmp423 >= tmp457
    tmp459 = tmp456 & tmp458
    tmp461 = 0.1
    tmp462 = tmp460 <= tmp461
    tmp463 = tmp459 & tmp462
    tmp466 = tmp465.to(tl.float32)
    tmp467 = 1.5
    tmp468 = tmp466 * tmp467
    tmp469 = triton_helpers.maximum(tmp468, tmp452)
    tmp470 = tmp464 <= tmp469
    tmp471 = tmp463 & tmp470
    tmp472 = tmp423 - tmp457
    tmp473 = 20.0
    tmp474 = tmp472 * tmp473
    tmp475 = triton_helpers.maximum(tmp474, tmp66)
    tmp476 = triton_helpers.minimum(tmp475, tmp69)
    tmp477 = 10.0
    tmp478 = tmp460 * tmp477
    tmp479 = tmp69 - tmp478
    tmp480 = triton_helpers.maximum(tmp479, tmp66)
    tmp481 = triton_helpers.minimum(tmp480, tmp69)
    tmp482 = tmp476 * tmp481
    tmp483 = -tmp464
    tmp484 = (tmp483 / tmp469)
    tmp485 = tl_math.exp(tmp484)
    tmp486 = tmp482 * tmp485
    tmp487 = tl.where(tmp471, tmp486, tmp66)
    tmp488 = tmp331 & tmp453
    tmp489 = tmp400 > tmp452
    tmp490 = tmp488 & tmp489
    tmp491 = tmp432 >= tmp457
    tmp492 = tmp490 & tmp491
    tmp494 = tmp493 <= tmp461
    tmp495 = tmp492 & tmp494
    tmp496 = tmp309 <= tmp469
    tmp497 = tmp495 & tmp496
    tmp498 = tmp432 - tmp457
    tmp499 = tmp498 * tmp473
    tmp500 = triton_helpers.maximum(tmp499, tmp66)
    tmp501 = triton_helpers.minimum(tmp500, tmp69)
    tmp502 = tmp493 * tmp477
    tmp503 = tmp69 - tmp502
    tmp504 = triton_helpers.maximum(tmp503, tmp66)
    tmp505 = triton_helpers.minimum(tmp504, tmp69)
    tmp506 = tmp501 * tmp505
    tmp507 = -tmp309
    tmp508 = (tmp507 / tmp469)
    tmp509 = tl_math.exp(tmp508)
    tmp510 = tmp506 * tmp509
    tmp511 = tl.where(tmp497, tmp510, tmp66)
    tmp512 = tmp353 & tmp453
    tmp513 = tmp362 > tmp452
    tmp514 = tmp512 & tmp513
    tmp515 = tmp441 >= tmp457
    tmp516 = tmp514 & tmp515
    tmp517 = tmp187 <= tmp461
    tmp518 = tmp516 & tmp517
    tmp519 = tmp45 <= tmp469
    tmp520 = tmp518 & tmp519
    tmp521 = tmp441 - tmp457
    tmp522 = tmp521 * tmp473
    tmp523 = triton_helpers.maximum(tmp522, tmp66)
    tmp524 = triton_helpers.minimum(tmp523, tmp69)
    tmp525 = tmp187 * tmp477
    tmp526 = tmp69 - tmp525
    tmp527 = triton_helpers.maximum(tmp526, tmp66)
    tmp528 = triton_helpers.minimum(tmp527, tmp69)
    tmp529 = tmp524 * tmp528
    tmp530 = -tmp45
    tmp531 = (tmp530 / tmp469)
    tmp532 = tl_math.exp(tmp531)
    tmp533 = tmp529 * tmp532
    tmp534 = tl.where(tmp520, tmp533, tmp66)
    tmp535 = tmp172 & tmp453
    tmp536 = tmp371 > tmp452
    tmp537 = tmp535 & tmp536
    tmp538 = tmp450 >= tmp457
    tmp539 = tmp537 & tmp538
    tmp540 = tmp190 <= tmp461
    tmp541 = tmp539 & tmp540
    tmp542 = tmp137 <= tmp469
    tmp543 = tmp541 & tmp542
    tmp544 = tmp450 - tmp457
    tmp545 = tmp544 * tmp473
    tmp546 = triton_helpers.maximum(tmp545, tmp66)
    tmp547 = triton_helpers.minimum(tmp546, tmp69)
    tmp548 = tmp190 * tmp477
    tmp549 = tmp69 - tmp548
    tmp550 = triton_helpers.maximum(tmp549, tmp66)
    tmp551 = triton_helpers.minimum(tmp550, tmp69)
    tmp552 = tmp547 * tmp551
    tmp553 = -tmp137
    tmp554 = (tmp553 / tmp469)
    tmp555 = tl_math.exp(tmp554)
    tmp556 = tmp552 * tmp555
    tmp557 = tl.where(tmp543, tmp556, tmp66)
    tl.store(in_out_ptr3 + (x0), tmp487, xmask)
    tl.store(in_out_ptr4 + (x0), tmp511, xmask)
    tl.store(in_out_ptr5 + (x0), tmp534, xmask)
    tl.store(in_out_ptr6 + (x0), tmp557, xmask)


import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*i1', 'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'in_ptr4': '*fp64', 'in_ptr5': '*i64', 'in_ptr6': '*i64', 'in_ptr7': '*fp32', 'in_ptr8': '*i64', 'in_ptr9': '*i64', 'in_ptr10': '*i32', 'in_ptr11': '*fp32', 'in_ptr12': '*i64', 'in_ptr13': '*i64', 'in_ptr14': '*fp64', 'out_ptr1': '*fp32', 'out_ptr7': '*fp32', 'out_ptr8': '*fp32', 'out_ptr10': '*fp64', 'out_ptr11': '*fp64', 'out_ptr12': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=84, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_abs_add_all_bitwise_and_div_eq_ge_gt_index_linalg_vector_norm_lt_maximum_mul_ne_ones_like_rsub_scalar_tensor_sub_where_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 51, 'num_reduction': 0, 'backend_hash': '29F2B9B886C58616D2BB0E915E350E62F3834460A30F937A653E082AAE8DE289', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_abs_add_all_bitwise_and_div_eq_ge_gt_index_linalg_vector_norm_lt_maximum_mul_ne_ones_like_rsub_scalar_tensor_sub_where_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, out_ptr1, out_ptr7, out_ptr8, out_ptr10, out_ptr11, out_ptr12, xnumel, XBLOCK : tl.constexpr):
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
    tmp46 = tl.load(in_ptr4 + (28))
    tmp47 = tl.broadcast_to(tmp46, [XBLOCK])
    tmp48 = tl.load(in_ptr5 + (x0), xmask)
    tmp59 = tl.load(in_ptr4 + (29))
    tmp60 = tl.broadcast_to(tmp59, [XBLOCK])
    tmp61 = tl.load(in_ptr6 + (x0), xmask)
    tmp70 = tl.load(in_ptr4 + (30))
    tmp71 = tl.broadcast_to(tmp70, [XBLOCK])
    tmp86 = tl.load(in_ptr4 + (31))
    tmp87 = tl.broadcast_to(tmp86, [XBLOCK])
    tmp90 = tl.load(in_ptr4 + (16))
    tmp91 = tl.broadcast_to(tmp90, [XBLOCK])
    tmp93 = tl.load(in_ptr4 + (17))
    tmp94 = tl.broadcast_to(tmp93, [XBLOCK])
    tmp97 = tl.load(in_ptr4 + (18))
    tmp98 = tl.broadcast_to(tmp97, [XBLOCK])
    tmp101 = tl.load(in_ptr4 + (19))
    tmp102 = tl.broadcast_to(tmp101, [XBLOCK])
    tmp110 = tl.load(in_ptr4 + (20))
    tmp111 = tl.broadcast_to(tmp110, [XBLOCK])
    tmp113 = tl.load(in_ptr4 + (21))
    tmp114 = tl.broadcast_to(tmp113, [XBLOCK])
    tmp117 = tl.load(in_ptr4 + (22))
    tmp118 = tl.broadcast_to(tmp117, [XBLOCK])
    tmp121 = tl.load(in_ptr4 + (23))
    tmp122 = tl.broadcast_to(tmp121, [XBLOCK])
    tmp126 = tl.load(in_ptr4 + (24))
    tmp127 = tl.broadcast_to(tmp126, [XBLOCK])
    tmp129 = tl.load(in_ptr4 + (25))
    tmp130 = tl.broadcast_to(tmp129, [XBLOCK])
    tmp133 = tl.load(in_ptr4 + (26))
    tmp134 = tl.broadcast_to(tmp133, [XBLOCK])
    tmp137 = tl.load(in_ptr4 + (27))
    tmp138 = tl.broadcast_to(tmp137, [XBLOCK])
    tmp142 = tl.load(in_ptr8 + (x0), xmask)
    tmp149 = tl.load(in_ptr9 + (x0), xmask)
    tmp192 = tl.load(in_out_ptr0 + (x0), xmask).to(tl.int1)
    tmp221 = tl.load(in_ptr12 + (x0), xmask)
    tmp227 = tl.load(in_ptr13 + (x0), xmask)
    tmp235 = tl.load(in_ptr14 + (28))
    tmp236 = tl.broadcast_to(tmp235, [XBLOCK])
    tmp238 = tl.load(in_ptr14 + (29))
    tmp239 = tl.broadcast_to(tmp238, [XBLOCK])
    tmp242 = tl.load(in_ptr14 + (30))
    tmp243 = tl.broadcast_to(tmp242, [XBLOCK])
    tmp246 = tl.load(in_ptr14 + (31))
    tmp247 = tl.broadcast_to(tmp246, [XBLOCK])
    tmp251 = tl.load(in_ptr14 + (16))
    tmp252 = tl.broadcast_to(tmp251, [XBLOCK])
    tmp254 = tl.load(in_ptr14 + (17))
    tmp255 = tl.broadcast_to(tmp254, [XBLOCK])
    tmp258 = tl.load(in_ptr14 + (18))
    tmp259 = tl.broadcast_to(tmp258, [XBLOCK])
    tmp262 = tl.load(in_ptr14 + (19))
    tmp263 = tl.broadcast_to(tmp262, [XBLOCK])
    tmp270 = tl.load(in_ptr14 + (20))
    tmp271 = tl.broadcast_to(tmp270, [XBLOCK])
    tmp273 = tl.load(in_ptr14 + (21))
    tmp274 = tl.broadcast_to(tmp273, [XBLOCK])
    tmp277 = tl.load(in_ptr14 + (22))
    tmp278 = tl.broadcast_to(tmp277, [XBLOCK])
    tmp281 = tl.load(in_ptr14 + (23))
    tmp282 = tl.broadcast_to(tmp281, [XBLOCK])
    tmp286 = tl.load(in_ptr14 + (24))
    tmp287 = tl.broadcast_to(tmp286, [XBLOCK])
    tmp289 = tl.load(in_ptr14 + (25))
    tmp290 = tl.broadcast_to(tmp289, [XBLOCK])
    tmp293 = tl.load(in_ptr14 + (26))
    tmp294 = tl.broadcast_to(tmp293, [XBLOCK])
    tmp297 = tl.load(in_ptr14 + (27))
    tmp298 = tl.broadcast_to(tmp297, [XBLOCK])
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
    tmp49 = tmp48.to(tl.float64)
    tmp50 = tl.full([1], 0.5, tl.float64)
    tmp51 = tmp49 + tmp50
    tmp52 = tl.full([1], 0.0005952380952380953, tl.float64)
    tmp53 = tmp51 * tmp52
    tmp54 = tl.full([1], 2.0, tl.float64)
    tmp55 = tmp53 * tmp54
    tmp56 = tl.full([1], 1.0, tl.float64)
    tmp57 = tmp55 - tmp56
    tmp58 = tmp47 * tmp57
    tmp62 = tmp61.to(tl.float64)
    tmp63 = tmp62 + tmp50
    tmp64 = tl.full([1], 0.0005681818181818182, tl.float64)
    tmp65 = tmp63 * tmp64
    tmp66 = tmp65 * tmp54
    tmp67 = tmp56 - tmp66
    tmp68 = tmp60 * tmp67
    tmp69 = tmp58 + tmp68
    tmp72 = tl.full([XBLOCK], 1760, tl.int32)
    tmp73 = tmp61 + tmp72
    tmp74 = tmp61 < 0
    tmp75 = tl.where(tmp74, tmp73, tmp61)
    tl.device_assert(((0 <= tmp75) & (tmp75 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp75 < 1760")
    tmp77 = tl.full([XBLOCK], 1680, tl.int32)
    tmp78 = tmp48 + tmp77
    tmp79 = tmp48 < 0
    tmp80 = tl.where(tmp79, tmp78, tmp48)
    tl.device_assert(((0 <= tmp80) & (tmp80 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp80 < 1680")
    tmp82 = tl.load(in_ptr7 + (59136000 + tmp80 + 1680*tmp75), xmask, eviction_policy='evict_last')
    tmp83 = tmp82.to(tl.float64)
    tmp84 = tmp71 * tmp83
    tmp85 = tmp69 + tmp84
    tmp88 = tmp87 * tmp56
    tmp89 = tmp85 + tmp88
    tmp92 = tmp91 * tmp57
    tmp95 = tmp94 * tmp67
    tmp96 = tmp92 + tmp95
    tmp99 = tmp98 * tmp83
    tmp100 = tmp96 + tmp99
    tmp103 = tmp102 * tmp56
    tmp104 = tmp100 + tmp103
    tmp105 = tl_math.abs(tmp89)
    tmp106 = tl.full([1], 1e-12, tl.float64)
    tmp107 = tmp105 > tmp106
    tmp108 = tl.where(tmp107, tmp89, tmp56)
    tmp109 = (tmp104 / tmp108)
    tmp112 = tmp111 * tmp57
    tmp115 = tmp114 * tmp67
    tmp116 = tmp112 + tmp115
    tmp119 = tmp118 * tmp83
    tmp120 = tmp116 + tmp119
    tmp123 = tmp122 * tmp56
    tmp124 = tmp120 + tmp123
    tmp125 = (tmp124 / tmp108)
    tmp128 = tmp127 * tmp57
    tmp131 = tmp130 * tmp67
    tmp132 = tmp128 + tmp131
    tmp135 = tmp134 * tmp83
    tmp136 = tmp132 + tmp135
    tmp139 = tmp138 * tmp56
    tmp140 = tmp136 + tmp139
    tmp141 = (tmp140 / tmp108)
    tmp143 = tl.full([1], 1759, tl.int64)
    tmp144 = triton_helpers.minimum(tmp142, tmp143)
    tmp145 = tmp144 + tmp72
    tmp146 = tmp144 < 0
    tmp147 = tl.where(tmp146, tmp145, tmp144)
    tl.device_assert(((0 <= tmp147) & (tmp147 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp147 < 1760")
    tmp150 = tmp149 + tmp77
    tmp151 = tmp149 < 0
    tmp152 = tl.where(tmp151, tmp150, tmp149)
    tl.device_assert(((0 <= tmp152) & (tmp152 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp152 < 1680")
    tmp154 = tl.load(in_ptr7 + (59136000 + tmp152 + 1680*tmp147), xmask, eviction_policy='evict_last')
    tmp155 = tmp154 == tmp154
    tmp156 = tl_math.abs(tmp154)
    tmp157 = float("inf")
    tmp158 = tmp156 != tmp157
    tmp159 = tmp155 & tmp158
    tmp160 = 0.0
    tmp161 = tmp154 >= tmp160
    tmp162 = tmp159 & tmp161
    tmp163 = 1.0
    tmp164 = tmp154 < tmp163
    tmp165 = tmp162 & tmp164
    tmp166 = tmp1 == tmp1
    tmp167 = tl_math.abs(tmp1)
    tmp168 = tl.full([1], float("inf"), tl.float64)
    tmp169 = tmp167 != tmp168
    tmp170 = tmp166 & tmp169
    tmp171 = tmp170 == 0
    tmp172 = tmp171.to(tl.int64)
    tmp173 = (tmp172 != 0)
    tmp174 = tmp5 == tmp5
    tmp175 = tl_math.abs(tmp5)
    tmp176 = tmp175 != tmp168
    tmp177 = tmp174 & tmp176
    tmp178 = tmp177 == 0
    tmp179 = tmp178.to(tl.int64)
    tmp180 = (tmp179 != 0)
    tmp181 = tmp173 | tmp180
    tmp182 = tmp10 == tmp10
    tmp183 = tl_math.abs(tmp10)
    tmp184 = tmp183 != tmp168
    tmp185 = tmp182 & tmp184
    tmp186 = tmp185 == 0
    tmp187 = tmp186.to(tl.int64)
    tmp188 = (tmp187 != 0)
    tmp189 = tmp181 | tmp188
    tmp190 = tmp189 == 0
    tmp191 = tmp165 & tmp190
    tmp193 = tmp27 == tmp27
    tmp194 = tl_math.abs(tmp27)
    tmp195 = tmp194 != tmp168
    tmp196 = tmp193 & tmp195
    tmp197 = tmp191 & tmp196
    tmp198 = tl.full([1], 1e-10, tl.float64)
    tmp199 = tmp27 > tmp198
    tmp200 = tmp197 & tmp199
    tmp201 = tmp192 & tmp200
    tmp202 = tl.load(in_ptr10 + (59136000 + 2*tmp152 + 3360*tmp147), xmask, eviction_policy='evict_last')
    tmp203 = tl.load(in_ptr10 + (2*tmp80 + 3360*tmp75), xmask, eviction_policy='evict_last')
    tmp204 = tmp202 == tmp203
    tmp205 = tmp204 == 0
    tmp206 = tmp205.to(tl.int64)
    tmp207 = (tmp206 != 0)
    tmp208 = tl.load(in_ptr10 + (59136001 + 2*tmp152 + 3360*tmp147), xmask, eviction_policy='evict_last')
    tmp209 = tl.load(in_ptr10 + (1 + 2*tmp80 + 3360*tmp75), xmask, eviction_policy='evict_last')
    tmp210 = tmp208 == tmp209
    tmp211 = tmp210 == 0
    tmp212 = tmp211.to(tl.int64)
    tmp213 = (tmp212 != 0)
    tmp214 = tmp207 | tmp213
    tmp215 = tmp214 == 0
    tmp216 = tmp201 & tmp215
    tmp217 = tl.load(in_ptr11 + (59136001 + 4*tmp152 + 6720*tmp147), xmask, eviction_policy='evict_last')
    tmp218 = tl.load(in_ptr11 + (1 + 4*tmp80 + 6720*tmp75), xmask, eviction_policy='evict_last')
    tmp219 = tmp217 - tmp218
    tmp220 = tl_math.abs(tmp219)
    tmp222 = triton_helpers.minimum(tmp221, tmp143)
    tmp223 = tmp222 + tmp72
    tmp224 = tmp222 < 0
    tmp225 = tl.where(tmp224, tmp223, tmp222)
    tl.device_assert(((0 <= tmp225) & (tmp225 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp225 < 1760")
    tmp228 = tmp227 + tmp77
    tmp229 = tmp227 < 0
    tmp230 = tl.where(tmp229, tmp228, tmp227)
    tl.device_assert(((0 <= tmp230) & (tmp230 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp230 < 1680")
    tmp232 = tl.load(in_ptr11 + (59136001 + 4*tmp230 + 6720*tmp225), xmask, eviction_policy='evict_last')
    tmp233 = tmp232 - tmp218
    tmp234 = tl_math.abs(tmp233)
    tmp237 = tmp236 * tmp109
    tmp240 = tmp239 * tmp125
    tmp241 = tmp237 + tmp240
    tmp244 = tmp243 * tmp141
    tmp245 = tmp241 + tmp244
    tmp248 = (tmp89 / tmp108)
    tmp249 = tmp247 * tmp248
    tmp250 = tmp245 + tmp249
    tmp253 = tmp252 * tmp109
    tmp256 = tmp255 * tmp125
    tmp257 = tmp253 + tmp256
    tmp260 = tmp259 * tmp141
    tmp261 = tmp257 + tmp260
    tmp264 = tmp263 * tmp248
    tmp265 = tmp261 + tmp264
    tmp266 = tl_math.abs(tmp250)
    tmp267 = tmp266 > tmp106
    tmp268 = tl.where(tmp267, tmp250, tmp56)
    tmp269 = (tmp265 / tmp268)
    tmp272 = tmp271 * tmp109
    tmp275 = tmp274 * tmp125
    tmp276 = tmp272 + tmp275
    tmp279 = tmp278 * tmp141
    tmp280 = tmp276 + tmp279
    tmp283 = tmp282 * tmp248
    tmp284 = tmp280 + tmp283
    tmp285 = (tmp284 / tmp268)
    tmp288 = tmp287 * tmp109
    tmp291 = tmp290 * tmp125
    tmp292 = tmp288 + tmp291
    tmp295 = tmp294 * tmp141
    tmp296 = tmp292 + tmp295
    tmp299 = tmp298 * tmp248
    tmp300 = tmp296 + tmp299
    tmp301 = (tmp300 / tmp268)
    tl.store(out_ptr1 + (x0), tmp45, xmask)
    tl.store(in_out_ptr0 + (x0), tmp216, xmask)
    tl.store(out_ptr7 + (x0), tmp220, xmask)
    tl.store(out_ptr8 + (x0), tmp234, xmask)
    tl.store(out_ptr10 + (x0), tmp269, xmask)
    tl.store(out_ptr11 + (x0), tmp285, xmask)
    tl.store(out_ptr12 + (x0), tmp301, xmask)

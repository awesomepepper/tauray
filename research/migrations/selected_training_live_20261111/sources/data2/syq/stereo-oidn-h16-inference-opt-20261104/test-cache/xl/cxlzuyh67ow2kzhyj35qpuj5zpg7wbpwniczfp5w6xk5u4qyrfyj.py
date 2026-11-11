
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 64, 'x': 256}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp16', 'in_ptr1': '*fp16', 'out_ptr0': '*fp16', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=84, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 8, 'num_reduction': 0, 'backend_hash': '29F2B9B886C58616D2BB0E915E350E62F3834460A30F937A653E082AAE8DE289', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'tiling_scores': {'y': 31232, 'x': 41472}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_0(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 64
    xnumel = 162
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    y1 = yindex // 32
    x2 = xindex
    y0 = (yindex % 32)
    y3 = yindex
    tmp0 = y1
    tmp1 = tl.full([1, 1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1, 1], 1, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.broadcast_to(x2, [YBLOCK, XBLOCK])
    tmp6 = tl.full([1, 1], 0, tl.int64)
    tmp7 = tmp5 >= tmp6
    tmp8 = tl.full([1, 1], 80, tl.int64)
    tmp9 = tmp5 < tmp8
    tmp10 = tmp9 & tmp4
    tmp11 = tl.load(in_ptr0 + (y0 + 32*(x2)), tmp10 & xmask & ymask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp12 = tmp5 >= tmp8
    tmp13 = tl.full([1, 1], 160, tl.int64)
    tmp14 = tmp5 < tmp13
    tmp15 = tmp12 & tmp14
    tmp16 = tmp15 & tmp4
    tmp17 = tl.load(in_ptr0 + (2560 + y0 + 32*((-80) + x2)), tmp16 & xmask & ymask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp18 = tmp5 >= tmp13
    tmp19 = tl.full([1, 1], 161, tl.int64)
    tmp20 = tmp5 < tmp19
    tmp21 = tmp18 & tmp20
    tmp22 = tmp21 & tmp4
    tmp23 = tl.load(in_ptr1 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp22 & xmask & ymask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp24 = tmp5 >= tmp19
    tmp25 = tl.full([1, 1], 162, tl.int64)
    tmp26 = tmp5 < tmp25
    tmp27 = tmp24 & tmp4
    tmp28 = tl.load(in_ptr1 + (tl.broadcast_to(32 + y0, [YBLOCK, XBLOCK])), tmp27 & xmask & ymask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp29 = tl.where(tmp21, tmp23, tmp28)
    tmp30 = tl.where(tmp15, tmp17, tmp29)
    tmp31 = tl.where(tmp9, tmp11, tmp30)
    tmp32 = tl.full(tmp31.shape, 0.0, tmp31.dtype)
    tmp33 = tl.where(tmp4, tmp31, tmp32)
    tmp34 = tmp0 >= tmp3
    tmp35 = tl.full([1, 1], 2, tl.int64)
    tmp36 = tmp0 < tmp35
    tmp37 = tl.broadcast_to(x2, [YBLOCK, XBLOCK])
    tmp38 = tl.full([1, 1], 0, tl.int64)
    tmp39 = tmp37 >= tmp38
    tmp40 = tl.full([1, 1], 80, tl.int64)
    tmp41 = tmp37 < tmp40
    tmp42 = tmp41 & tmp34
    tmp43 = tl.load(in_ptr0 + (2560 + y0 + 32*(x2)), tmp42 & xmask & ymask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp44 = tmp37 >= tmp40
    tmp45 = tl.full([1, 1], 160, tl.int64)
    tmp46 = tmp37 < tmp45
    tmp47 = tmp44 & tmp46
    tmp48 = tmp47 & tmp34
    tmp49 = tl.load(in_ptr0 + (y0 + 32*((-80) + x2)), tmp48 & xmask & ymask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp50 = tmp37 >= tmp45
    tmp51 = tl.full([1, 1], 161, tl.int64)
    tmp52 = tmp37 < tmp51
    tmp53 = tmp50 & tmp52
    tmp54 = tmp53 & tmp34
    tmp55 = tl.load(in_ptr1 + (tl.broadcast_to(32 + y0, [YBLOCK, XBLOCK])), tmp54 & xmask & ymask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp56 = tmp37 >= tmp51
    tmp57 = tl.full([1, 1], 162, tl.int64)
    tmp58 = tmp37 < tmp57
    tmp59 = tmp56 & tmp34
    tmp60 = tl.load(in_ptr1 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp59 & xmask & ymask, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp61 = tl.where(tmp53, tmp55, tmp60)
    tmp62 = tl.where(tmp47, tmp49, tmp61)
    tmp63 = tl.where(tmp41, tmp43, tmp62)
    tmp64 = tl.full(tmp63.shape, 0.0, tmp63.dtype)
    tmp65 = tl.where(tmp34, tmp63, tmp64)
    tmp66 = tl.where(tmp4, tmp33, tmp65)
    tl.store(out_ptr0 + (x2 + 162*y3), tmp66, xmask & ymask)

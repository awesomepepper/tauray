# AOT ID: ['0_inference']
from ctypes import c_void_p, c_long, c_int
import torch
import math
import random
import os
import tempfile
from math import inf, nan
from cmath import nanj
from torch._inductor.hooks import run_intermediate_hooks
from torch._inductor.utils import maybe_profile
from torch._inductor.codegen.memory_planning import _align as align
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.select_algorithm import extern_kernels
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import start_graph, end_graph
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
from torch._C import _cuda_getCurrentRawStream as get_raw_stream

aten = torch.ops.aten
inductor_ops = torch.ops.inductor
_quantized = torch.ops._quantized
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
assert_alignment = torch._C._dynamo.guards.assert_alignment
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
alloc_from_pool = torch.ops.inductor._alloc_from_pool
async_compile = AsyncCompile()
empty_strided_p2p = torch._C._distributed_c10d._SymmetricMemory.empty_strided_p2p


# kernel path: /data2/syq/stereo-oidn-seven-comparison-20261022/inductor/fz/cfzxiydg7iilxavxsbslytpjlj2gxtuztaea6t76owo5wqjvtwwf.py
# Topologically Sorted Source Nodes: [double, x, truediv, mul, sub, mul_2, double_1, y, truediv_1, mul_1, sub_1, mul_3, add_2, getitem, double_2, mul_4, add_3, ones_like, mul_5, t, mul_14, mul_15, add_11, mul_16, add_12, mul_17, t_3, abs_1, gt, where, truediv_2, mul_18, mul_6, mul_7, add_5, mul_8, add_6, mul_9, t_1, truediv_3, mul_19, add_14, mul_10, mul_11, add_8, mul_12, add_9, mul_13, t_2, truediv_4, mul_20, add_15, truediv_5, mul_21, t_4, mul_30, mul_31, add_23, mul_32, add_24, mul_33, add_25, abs_2, gt_1, where_1, truediv_6, mul_22, mul_23, add_17, mul_24, add_18, mul_25, t_5, truediv_7, mul_26, mul_27, add_20, mul_28, add_21, mul_29, t_6, truediv_8, add_26, truediv_9, mul_34, sub_2, mul_36, truediv_10, mul_35, sub_3, mul_37, add_27, double_3, mul_38, add_28, ones_like_1, mul_39, t_7, mul_48, mul_49, add_36, mul_50, add_37, mul_51, t_10, abs_3, gt_2, where_2, truediv_11, mul_52, mul_40, mul_41, add_30, mul_42, add_31, mul_43, t_8, truediv_12, mul_53, add_39, mul_44, mul_45, add_33, mul_46, add_34, mul_47, t_9, truediv_13, mul_54, add_40, truediv_14, mul_55, t_11, mul_64, mul_65, add_48, mul_66, add_49, mul_67, add_50, abs_4, gt_3, where_3, truediv_15, mul_56, mul_57, add_42, mul_58, add_43, mul_59, t_12, truediv_16, mul_60, mul_61, add_45, mul_62, add_46, mul_63, t_13, truediv_17, truediv_18, mul_68, sub_5, mul_70, add_51, truediv_19, mul_69, sub_6, mul_71, add_52, double_4, mul_72, add_53, ones_like_2, mul_73, t_14, mul_82, mul_83, add_61, mul_84, add_62, mul_85, t_17, abs_5, gt_4, where_4, truediv_20, mul_86, mul_74, mul_75, add_55, mul_76, add_56, mul_77, t_15, truediv_21, mul_87, add_64, mul_78, mul_79, add_58, mul_80, add_59, mul_81, t_16, truediv_22, mul_88, add_65, truediv_23, mul_89, t_18, mul_98, mul_99, add_73, mul_100, add_74, mul_101, add_75, abs_6, gt_5, where_5, truediv_24, mul_90, mul_91, add_67, mul_92, add_68, mul_93, t_19, truediv_25, mul_94, mul_95, add_70, mul_96, add_71, mul_97, t_20, truediv_26], Original ATen: [aten._to_copy, aten.add, aten.div, aten.mul, aten.sub, aten.rsub, aten.index, aten.ones_like, aten.abs, aten.gt, aten.scalar_tensor, aten.where]
# Source node to ATen node mapping:
#   abs_1 => abs_1
#   abs_2 => abs_2
#   abs_3 => abs_3
#   abs_4 => abs_4
#   abs_5 => abs_5
#   abs_6 => abs_6
#   add_11 => add_11
#   add_12 => add_12
#   add_14 => add_14
#   add_15 => add_15
#   add_17 => add_17
#   add_18 => add_18
#   add_2 => add_2
#   add_20 => add_20
#   add_21 => add_21
#   add_23 => add_23
#   add_24 => add_24
#   add_25 => add_25
#   add_26 => add_26
#   add_27 => add_27
#   add_28 => add_28
#   add_3 => add_3
#   add_30 => add_30
#   add_31 => add_31
#   add_33 => add_33
#   add_34 => add_34
#   add_36 => add_36
#   add_37 => add_37
#   add_39 => add_39
#   add_40 => add_40
#   add_42 => add_42
#   add_43 => add_43
#   add_45 => add_45
#   add_46 => add_46
#   add_48 => add_48
#   add_49 => add_49
#   add_5 => add_5
#   add_50 => add_50
#   add_51 => add_51
#   add_52 => add_52
#   add_53 => add_53
#   add_55 => add_55
#   add_56 => add_56
#   add_58 => add_58
#   add_59 => add_59
#   add_6 => add_6
#   add_61 => add_61
#   add_62 => add_62
#   add_64 => add_64
#   add_65 => add_65
#   add_67 => add_67
#   add_68 => add_68
#   add_70 => add_70
#   add_71 => add_71
#   add_73 => add_73
#   add_74 => add_74
#   add_75 => add_75
#   add_8 => add_8
#   add_9 => add_9
#   double => convert_element_type
#   double_1 => convert_element_type_1
#   double_2 => convert_element_type_2
#   double_3 => convert_element_type_3
#   double_4 => convert_element_type_4
#   getitem => index
#   gt => gt
#   gt_1 => gt_1
#   gt_2 => gt_2
#   gt_3 => gt_3
#   gt_4 => gt_4
#   gt_5 => gt_5
#   mul => mul
#   mul_1 => mul_1
#   mul_10 => mul_10
#   mul_100 => mul_100
#   mul_101 => mul_101
#   mul_11 => mul_11
#   mul_12 => mul_12
#   mul_13 => mul_13
#   mul_14 => mul_14
#   mul_15 => mul_15
#   mul_16 => mul_16
#   mul_17 => mul_17
#   mul_18 => mul_18
#   mul_19 => mul_19
#   mul_2 => mul_2
#   mul_20 => mul_20
#   mul_21 => mul_21
#   mul_22 => mul_22
#   mul_23 => mul_23
#   mul_24 => mul_24
#   mul_25 => mul_25
#   mul_26 => mul_26
#   mul_27 => mul_27
#   mul_28 => mul_28
#   mul_29 => mul_29
#   mul_3 => mul_3
#   mul_30 => mul_30
#   mul_31 => mul_31
#   mul_32 => mul_32
#   mul_33 => mul_33
#   mul_34 => mul_34
#   mul_35 => mul_35
#   mul_36 => mul_36
#   mul_37 => mul_37
#   mul_38 => mul_38
#   mul_39 => mul_39
#   mul_4 => mul_4
#   mul_40 => mul_40
#   mul_41 => mul_41
#   mul_42 => mul_42
#   mul_43 => mul_43
#   mul_44 => mul_44
#   mul_45 => mul_45
#   mul_46 => mul_46
#   mul_47 => mul_47
#   mul_48 => mul_48
#   mul_49 => mul_49
#   mul_5 => mul_5
#   mul_50 => mul_50
#   mul_51 => mul_51
#   mul_52 => mul_52
#   mul_53 => mul_53
#   mul_54 => mul_54
#   mul_55 => mul_55
#   mul_56 => mul_56
#   mul_57 => mul_57
#   mul_58 => mul_58
#   mul_59 => mul_59
#   mul_6 => mul_6
#   mul_60 => mul_60
#   mul_61 => mul_61
#   mul_62 => mul_62
#   mul_63 => mul_63
#   mul_64 => mul_64
#   mul_65 => mul_65
#   mul_66 => mul_66
#   mul_67 => mul_67
#   mul_68 => mul_68
#   mul_69 => mul_69
#   mul_7 => mul_7
#   mul_70 => mul_70
#   mul_71 => mul_71
#   mul_72 => mul_72
#   mul_73 => mul_73
#   mul_74 => mul_74
#   mul_75 => mul_75
#   mul_76 => mul_76
#   mul_77 => mul_77
#   mul_78 => mul_78
#   mul_79 => mul_79
#   mul_8 => mul_8
#   mul_80 => mul_80
#   mul_81 => mul_81
#   mul_82 => mul_82
#   mul_83 => mul_83
#   mul_84 => mul_84
#   mul_85 => mul_85
#   mul_86 => mul_86
#   mul_87 => mul_87
#   mul_88 => mul_88
#   mul_89 => mul_89
#   mul_9 => mul_9
#   mul_90 => mul_90
#   mul_91 => mul_91
#   mul_92 => mul_92
#   mul_93 => mul_93
#   mul_94 => mul_94
#   mul_95 => mul_95
#   mul_96 => mul_96
#   mul_97 => mul_97
#   mul_98 => mul_98
#   mul_99 => mul_99
#   ones_like => full_default
#   ones_like_1 => full_default_3
#   ones_like_2 => full_default_6
#   sub => sub
#   sub_1 => sub_1
#   sub_2 => sub_2
#   sub_3 => sub_3
#   sub_5 => sub_5
#   sub_6 => sub_6
#   t => add_4
#   t_1 => add_7
#   t_10 => add_38
#   t_11 => add_41
#   t_12 => add_44
#   t_13 => add_47
#   t_14 => add_54
#   t_15 => add_57
#   t_16 => add_60
#   t_17 => add_63
#   t_18 => add_66
#   t_19 => add_69
#   t_2 => add_10
#   t_20 => add_72
#   t_3 => add_13
#   t_4 => add_16
#   t_5 => add_19
#   t_6 => add_22
#   t_7 => add_29
#   t_8 => add_32
#   t_9 => add_35
#   truediv => div
#   truediv_1 => div_1
#   truediv_10 => div_10
#   truediv_11 => div_11
#   truediv_12 => div_12
#   truediv_13 => div_13
#   truediv_14 => div_14
#   truediv_15 => div_15
#   truediv_16 => div_16
#   truediv_17 => div_17
#   truediv_18 => div_18
#   truediv_19 => div_19
#   truediv_2 => div_2
#   truediv_20 => div_20
#   truediv_21 => div_21
#   truediv_22 => div_22
#   truediv_23 => div_23
#   truediv_24 => div_24
#   truediv_25 => div_25
#   truediv_26 => div_26
#   truediv_3 => div_3
#   truediv_4 => div_4
#   truediv_5 => div_5
#   truediv_6 => div_6
#   truediv_7 => div_7
#   truediv_8 => div_8
#   truediv_9 => div_9
#   where => full_default_1, where
#   where_1 => full_default_2, where_1
#   where_2 => full_default_4, where_2
#   where_3 => full_default_5, where_3
#   where_4 => full_default_7, where_4
#   where_5 => full_default_8, where_5
#   x => add
#   y => add_1
# Graph fragment:
#   %convert_element_type : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg2_1, torch.float64), kwargs = {})
#   %add : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type, 0.5), kwargs = {})
#   %div : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add, 1680), kwargs = {})
#   %mul : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div, 2), kwargs = {})
#   %sub : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul, 1), kwargs = {})
#   %mul_2 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_5, %sub), kwargs = {})
#   %convert_element_type_1 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg1_1, torch.float64), kwargs = {})
#   %add_1 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_1, 0.5), kwargs = {})
#   %div_1 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_1, 1760), kwargs = {})
#   %mul_1 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_1, 2), kwargs = {})
#   %sub_1 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_1), kwargs = {})
#   %mul_3 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_7, %sub_1), kwargs = {})
#   %add_2 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_2, %mul_3), kwargs = {})
#   %index : [num_users=7] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1, [%arg1_1, %arg2_1]), kwargs = {})
#   %convert_element_type_2 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index, torch.float64), kwargs = {})
#   %mul_4 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_9, %convert_element_type_2), kwargs = {})
#   %add_3 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_2, %mul_4), kwargs = {})
#   %full_default : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_5 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_11, %full_default), kwargs = {})
#   %add_4 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_3, %mul_5), kwargs = {})
#   %mul_14 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_29, %sub), kwargs = {})
#   %mul_15 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_31, %sub_1), kwargs = {})
#   %add_11 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_14, %mul_15), kwargs = {})
#   %mul_16 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_33, %convert_element_type_2), kwargs = {})
#   %add_12 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_11, %mul_16), kwargs = {})
#   %mul_17 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_35, %full_default), kwargs = {})
#   %add_13 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_12, %mul_17), kwargs = {})
#   %abs_1 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_13,), kwargs = {})
#   %gt : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_1, 1e-12), kwargs = {})
#   %full_default_1 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt, %add_13, %full_default_1), kwargs = {})
#   %div_2 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_4, %where), kwargs = {})
#   %mul_18 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_37, %div_2), kwargs = {})
#   %mul_6 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_13, %sub), kwargs = {})
#   %mul_7 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_15, %sub_1), kwargs = {})
#   %add_5 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_6, %mul_7), kwargs = {})
#   %mul_8 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_17, %convert_element_type_2), kwargs = {})
#   %add_6 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_5, %mul_8), kwargs = {})
#   %mul_9 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_19, %full_default), kwargs = {})
#   %add_7 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_6, %mul_9), kwargs = {})
#   %div_3 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_7, %where), kwargs = {})
#   %mul_19 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_39, %div_3), kwargs = {})
#   %add_14 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_18, %mul_19), kwargs = {})
#   %mul_10 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_21, %sub), kwargs = {})
#   %mul_11 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_23, %sub_1), kwargs = {})
#   %add_8 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_10, %mul_11), kwargs = {})
#   %mul_12 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_25, %convert_element_type_2), kwargs = {})
#   %add_9 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_8, %mul_12), kwargs = {})
#   %mul_13 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_27, %full_default), kwargs = {})
#   %add_10 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_9, %mul_13), kwargs = {})
#   %div_4 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_10, %where), kwargs = {})
#   %mul_20 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_41, %div_4), kwargs = {})
#   %add_15 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_14, %mul_20), kwargs = {})
#   %div_5 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_13, %where), kwargs = {})
#   %mul_21 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_43, %div_5), kwargs = {})
#   %add_16 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_15, %mul_21), kwargs = {})
#   %mul_30 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_61, %div_2), kwargs = {})
#   %mul_31 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_63, %div_3), kwargs = {})
#   %add_23 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_30, %mul_31), kwargs = {})
#   %mul_32 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_65, %div_4), kwargs = {})
#   %add_24 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_23, %mul_32), kwargs = {})
#   %mul_33 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_67, %div_5), kwargs = {})
#   %add_25 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_24, %mul_33), kwargs = {})
#   %abs_2 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_25,), kwargs = {})
#   %gt_1 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_2, 1e-12), kwargs = {})
#   %full_default_2 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_1 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_1, %add_25, %full_default_2), kwargs = {})
#   %div_6 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_16, %where_1), kwargs = {})
#   %mul_22 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_45, %div_2), kwargs = {})
#   %mul_23 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_47, %div_3), kwargs = {})
#   %add_17 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_22, %mul_23), kwargs = {})
#   %mul_24 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_49, %div_4), kwargs = {})
#   %add_18 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_17, %mul_24), kwargs = {})
#   %mul_25 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_51, %div_5), kwargs = {})
#   %add_19 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_18, %mul_25), kwargs = {})
#   %div_7 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_19, %where_1), kwargs = {})
#   %mul_26 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_53, %div_2), kwargs = {})
#   %mul_27 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_55, %div_3), kwargs = {})
#   %add_20 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_26, %mul_27), kwargs = {})
#   %mul_28 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_57, %div_4), kwargs = {})
#   %add_21 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_20, %mul_28), kwargs = {})
#   %mul_29 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_59, %div_5), kwargs = {})
#   %add_22 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_21, %mul_29), kwargs = {})
#   %div_8 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_22, %where_1), kwargs = {})
#   %add_26 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, 1), kwargs = {})
#   %div_9 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_26, 1680), kwargs = {})
#   %mul_34 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_9, 2), kwargs = {})
#   %sub_2 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_34, 1), kwargs = {})
#   %mul_36 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_69, %sub_2), kwargs = {})
#   %div_10 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_1, 1760), kwargs = {})
#   %mul_35 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_10, 2), kwargs = {})
#   %sub_3 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_35), kwargs = {})
#   %mul_37 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_71, %sub_3), kwargs = {})
#   %add_27 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_36, %mul_37), kwargs = {})
#   %convert_element_type_3 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index, torch.float64), kwargs = {})
#   %mul_38 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_73, %convert_element_type_3), kwargs = {})
#   %add_28 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_27, %mul_38), kwargs = {})
#   %full_default_3 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_39 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_75, %full_default_3), kwargs = {})
#   %add_29 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_28, %mul_39), kwargs = {})
#   %mul_48 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_93, %sub_2), kwargs = {})
#   %mul_49 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_95, %sub_3), kwargs = {})
#   %add_36 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_48, %mul_49), kwargs = {})
#   %mul_50 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_97, %convert_element_type_3), kwargs = {})
#   %add_37 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_36, %mul_50), kwargs = {})
#   %mul_51 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_99, %full_default_3), kwargs = {})
#   %add_38 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_37, %mul_51), kwargs = {})
#   %abs_3 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_38,), kwargs = {})
#   %gt_2 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_3, 1e-12), kwargs = {})
#   %full_default_4 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_2 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_2, %add_38, %full_default_4), kwargs = {})
#   %div_11 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_29, %where_2), kwargs = {})
#   %mul_52 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_101, %div_11), kwargs = {})
#   %mul_40 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_77, %sub_2), kwargs = {})
#   %mul_41 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_79, %sub_3), kwargs = {})
#   %add_30 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_40, %mul_41), kwargs = {})
#   %mul_42 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_81, %convert_element_type_3), kwargs = {})
#   %add_31 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_30, %mul_42), kwargs = {})
#   %mul_43 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_83, %full_default_3), kwargs = {})
#   %add_32 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_31, %mul_43), kwargs = {})
#   %div_12 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_32, %where_2), kwargs = {})
#   %mul_53 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_103, %div_12), kwargs = {})
#   %add_39 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_52, %mul_53), kwargs = {})
#   %mul_44 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_85, %sub_2), kwargs = {})
#   %mul_45 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_87, %sub_3), kwargs = {})
#   %add_33 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_44, %mul_45), kwargs = {})
#   %mul_46 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_89, %convert_element_type_3), kwargs = {})
#   %add_34 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_33, %mul_46), kwargs = {})
#   %mul_47 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_91, %full_default_3), kwargs = {})
#   %add_35 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_34, %mul_47), kwargs = {})
#   %div_13 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_35, %where_2), kwargs = {})
#   %mul_54 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_105, %div_13), kwargs = {})
#   %add_40 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_39, %mul_54), kwargs = {})
#   %div_14 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_38, %where_2), kwargs = {})
#   %mul_55 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_107, %div_14), kwargs = {})
#   %add_41 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_40, %mul_55), kwargs = {})
#   %mul_64 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_125, %div_11), kwargs = {})
#   %mul_65 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_127, %div_12), kwargs = {})
#   %add_48 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_64, %mul_65), kwargs = {})
#   %mul_66 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_129, %div_13), kwargs = {})
#   %add_49 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_48, %mul_66), kwargs = {})
#   %mul_67 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_131, %div_14), kwargs = {})
#   %add_50 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_49, %mul_67), kwargs = {})
#   %abs_4 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_50,), kwargs = {})
#   %gt_3 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_4, 1e-12), kwargs = {})
#   %full_default_5 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_3 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_3, %add_50, %full_default_5), kwargs = {})
#   %div_15 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_41, %where_3), kwargs = {})
#   %mul_56 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_109, %div_11), kwargs = {})
#   %mul_57 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_111, %div_12), kwargs = {})
#   %add_42 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_56, %mul_57), kwargs = {})
#   %mul_58 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_113, %div_13), kwargs = {})
#   %add_43 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_42, %mul_58), kwargs = {})
#   %mul_59 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_115, %div_14), kwargs = {})
#   %add_44 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_43, %mul_59), kwargs = {})
#   %div_16 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_44, %where_3), kwargs = {})
#   %mul_60 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_117, %div_11), kwargs = {})
#   %mul_61 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_119, %div_12), kwargs = {})
#   %add_45 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_60, %mul_61), kwargs = {})
#   %mul_62 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_121, %div_13), kwargs = {})
#   %add_46 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_45, %mul_62), kwargs = {})
#   %mul_63 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_123, %div_14), kwargs = {})
#   %add_47 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_46, %mul_63), kwargs = {})
#   %div_17 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_47, %where_3), kwargs = {})
#   %div_18 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add, 1680), kwargs = {})
#   %mul_68 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_18, 2), kwargs = {})
#   %sub_5 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_68, 1), kwargs = {})
#   %mul_70 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_133, %sub_5), kwargs = {})
#   %add_51 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_1, 1), kwargs = {})
#   %div_19 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_51, 1760), kwargs = {})
#   %mul_69 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_19, 2), kwargs = {})
#   %sub_6 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_69), kwargs = {})
#   %mul_71 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_135, %sub_6), kwargs = {})
#   %add_52 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_70, %mul_71), kwargs = {})
#   %convert_element_type_4 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index, torch.float64), kwargs = {})
#   %mul_72 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_137, %convert_element_type_4), kwargs = {})
#   %add_53 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_52, %mul_72), kwargs = {})
#   %full_default_6 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_73 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_139, %full_default_6), kwargs = {})
#   %add_54 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_53, %mul_73), kwargs = {})
#   %mul_82 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_157, %sub_5), kwargs = {})
#   %mul_83 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_159, %sub_6), kwargs = {})
#   %add_61 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_82, %mul_83), kwargs = {})
#   %mul_84 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_161, %convert_element_type_4), kwargs = {})
#   %add_62 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_61, %mul_84), kwargs = {})
#   %mul_85 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_163, %full_default_6), kwargs = {})
#   %add_63 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_62, %mul_85), kwargs = {})
#   %abs_5 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_63,), kwargs = {})
#   %gt_4 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_5, 1e-12), kwargs = {})
#   %full_default_7 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_4 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_4, %add_63, %full_default_7), kwargs = {})
#   %div_20 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_54, %where_4), kwargs = {})
#   %mul_86 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_165, %div_20), kwargs = {})
#   %mul_74 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_141, %sub_5), kwargs = {})
#   %mul_75 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_143, %sub_6), kwargs = {})
#   %add_55 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_74, %mul_75), kwargs = {})
#   %mul_76 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_145, %convert_element_type_4), kwargs = {})
#   %add_56 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_55, %mul_76), kwargs = {})
#   %mul_77 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_147, %full_default_6), kwargs = {})
#   %add_57 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_56, %mul_77), kwargs = {})
#   %div_21 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_57, %where_4), kwargs = {})
#   %mul_87 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_167, %div_21), kwargs = {})
#   %add_64 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_86, %mul_87), kwargs = {})
#   %mul_78 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_149, %sub_5), kwargs = {})
#   %mul_79 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_151, %sub_6), kwargs = {})
#   %add_58 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_78, %mul_79), kwargs = {})
#   %mul_80 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_153, %convert_element_type_4), kwargs = {})
#   %add_59 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_58, %mul_80), kwargs = {})
#   %mul_81 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_155, %full_default_6), kwargs = {})
#   %add_60 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_59, %mul_81), kwargs = {})
#   %div_22 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_60, %where_4), kwargs = {})
#   %mul_88 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_169, %div_22), kwargs = {})
#   %add_65 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_64, %mul_88), kwargs = {})
#   %div_23 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_63, %where_4), kwargs = {})
#   %mul_89 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_171, %div_23), kwargs = {})
#   %add_66 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_65, %mul_89), kwargs = {})
#   %mul_98 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_189, %div_20), kwargs = {})
#   %mul_99 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_191, %div_21), kwargs = {})
#   %add_73 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_98, %mul_99), kwargs = {})
#   %mul_100 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_193, %div_22), kwargs = {})
#   %add_74 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_73, %mul_100), kwargs = {})
#   %mul_101 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_195, %div_23), kwargs = {})
#   %add_75 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_74, %mul_101), kwargs = {})
#   %abs_6 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_75,), kwargs = {})
#   %gt_5 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_6, 1e-12), kwargs = {})
#   %full_default_8 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_5 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_5, %add_75, %full_default_8), kwargs = {})
#   %div_24 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_66, %where_5), kwargs = {})
#   %mul_90 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_173, %div_20), kwargs = {})
#   %mul_91 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_175, %div_21), kwargs = {})
#   %add_67 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_90, %mul_91), kwargs = {})
#   %mul_92 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_177, %div_22), kwargs = {})
#   %add_68 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_67, %mul_92), kwargs = {})
#   %mul_93 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_179, %div_23), kwargs = {})
#   %add_69 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_68, %mul_93), kwargs = {})
#   %div_25 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_69, %where_5), kwargs = {})
#   %mul_94 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_181, %div_20), kwargs = {})
#   %mul_95 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_183, %div_21), kwargs = {})
#   %add_70 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_94, %mul_95), kwargs = {})
#   %mul_96 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_185, %div_22), kwargs = {})
#   %add_71 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_70, %mul_96), kwargs = {})
#   %mul_97 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_187, %div_23), kwargs = {})
#   %add_72 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_71, %mul_97), kwargs = {})
#   %div_26 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_72, %where_5), kwargs = {})
triton_poi_fused__to_copy_abs_add_div_gt_index_mul_ones_like_rsub_scalar_tensor_sub_where_0 = async_compile.triton('triton_poi_fused__to_copy_abs_add_div_gt_index_mul_ones_like_rsub_scalar_tensor_sub_where_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*i64', 'in_ptr2': '*i64', 'in_ptr3': '*fp32', 'in_ptr4': '*fp64', 'out_ptr13': '*fp64', 'out_ptr14': '*fp64', 'out_ptr15': '*fp64', 'out_ptr17': '*fp64', 'out_ptr18': '*fp64', 'out_ptr19': '*fp64', 'out_ptr21': '*fp64', 'out_ptr22': '*fp64', 'out_ptr23': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=84, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_abs_add_div_gt_index_mul_ones_like_rsub_scalar_tensor_sub_where_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 34, 'num_reduction': 0, 'backend_hash': '29F2B9B886C58616D2BB0E915E350E62F3834460A30F937A653E082AAE8DE289', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_abs_add_div_gt_index_mul_ones_like_rsub_scalar_tensor_sub_where_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr13, out_ptr14, out_ptr15, out_ptr17, out_ptr18, out_ptr19, out_ptr21, out_ptr22, out_ptr23, xnumel, XBLOCK : tl.constexpr):
    xnumel = 184800
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (12))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = tl.load(in_ptr1 + (x0), xmask)
    tmp13 = tl.load(in_ptr0 + (13))
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK])
    tmp15 = tl.load(in_ptr2 + (x0), xmask)
    tmp24 = tl.load(in_ptr0 + (14))
    tmp25 = tl.broadcast_to(tmp24, [XBLOCK])
    tmp40 = tl.load(in_ptr0 + (15))
    tmp41 = tl.broadcast_to(tmp40, [XBLOCK])
    tmp44 = tl.load(in_ptr0 + (0))
    tmp45 = tl.broadcast_to(tmp44, [XBLOCK])
    tmp47 = tl.load(in_ptr0 + (1))
    tmp48 = tl.broadcast_to(tmp47, [XBLOCK])
    tmp51 = tl.load(in_ptr0 + (2))
    tmp52 = tl.broadcast_to(tmp51, [XBLOCK])
    tmp55 = tl.load(in_ptr0 + (3))
    tmp56 = tl.broadcast_to(tmp55, [XBLOCK])
    tmp64 = tl.load(in_ptr0 + (4))
    tmp65 = tl.broadcast_to(tmp64, [XBLOCK])
    tmp67 = tl.load(in_ptr0 + (5))
    tmp68 = tl.broadcast_to(tmp67, [XBLOCK])
    tmp71 = tl.load(in_ptr0 + (6))
    tmp72 = tl.broadcast_to(tmp71, [XBLOCK])
    tmp75 = tl.load(in_ptr0 + (7))
    tmp76 = tl.broadcast_to(tmp75, [XBLOCK])
    tmp80 = tl.load(in_ptr0 + (8))
    tmp81 = tl.broadcast_to(tmp80, [XBLOCK])
    tmp83 = tl.load(in_ptr0 + (9))
    tmp84 = tl.broadcast_to(tmp83, [XBLOCK])
    tmp87 = tl.load(in_ptr0 + (10))
    tmp88 = tl.broadcast_to(tmp87, [XBLOCK])
    tmp91 = tl.load(in_ptr0 + (11))
    tmp92 = tl.broadcast_to(tmp91, [XBLOCK])
    tmp136 = tl.load(in_ptr4 + (12))
    tmp137 = tl.broadcast_to(tmp136, [XBLOCK])
    tmp139 = tl.load(in_ptr4 + (13))
    tmp140 = tl.broadcast_to(tmp139, [XBLOCK])
    tmp143 = tl.load(in_ptr4 + (14))
    tmp144 = tl.broadcast_to(tmp143, [XBLOCK])
    tmp147 = tl.load(in_ptr4 + (15))
    tmp148 = tl.broadcast_to(tmp147, [XBLOCK])
    tmp152 = tl.load(in_ptr4 + (0))
    tmp153 = tl.broadcast_to(tmp152, [XBLOCK])
    tmp155 = tl.load(in_ptr4 + (1))
    tmp156 = tl.broadcast_to(tmp155, [XBLOCK])
    tmp159 = tl.load(in_ptr4 + (2))
    tmp160 = tl.broadcast_to(tmp159, [XBLOCK])
    tmp163 = tl.load(in_ptr4 + (3))
    tmp164 = tl.broadcast_to(tmp163, [XBLOCK])
    tmp171 = tl.load(in_ptr4 + (4))
    tmp172 = tl.broadcast_to(tmp171, [XBLOCK])
    tmp174 = tl.load(in_ptr4 + (5))
    tmp175 = tl.broadcast_to(tmp174, [XBLOCK])
    tmp178 = tl.load(in_ptr4 + (6))
    tmp179 = tl.broadcast_to(tmp178, [XBLOCK])
    tmp182 = tl.load(in_ptr4 + (7))
    tmp183 = tl.broadcast_to(tmp182, [XBLOCK])
    tmp187 = tl.load(in_ptr4 + (8))
    tmp188 = tl.broadcast_to(tmp187, [XBLOCK])
    tmp190 = tl.load(in_ptr4 + (9))
    tmp191 = tl.broadcast_to(tmp190, [XBLOCK])
    tmp194 = tl.load(in_ptr4 + (10))
    tmp195 = tl.broadcast_to(tmp194, [XBLOCK])
    tmp198 = tl.load(in_ptr4 + (11))
    tmp199 = tl.broadcast_to(tmp198, [XBLOCK])
    tmp3 = tmp2.to(tl.float64)
    tmp4 = tl.full([1], 0.5, tl.float64)
    tmp5 = tmp3 + tmp4
    tmp6 = tl.full([1], 0.0005952380952380953, tl.float64)
    tmp7 = tmp5 * tmp6
    tmp8 = tl.full([1], 2.0, tl.float64)
    tmp9 = tmp7 * tmp8
    tmp10 = tl.full([1], 1.0, tl.float64)
    tmp11 = tmp9 - tmp10
    tmp12 = tmp1 * tmp11
    tmp16 = tmp15.to(tl.float64)
    tmp17 = tmp16 + tmp4
    tmp18 = tl.full([1], 0.0005681818181818182, tl.float64)
    tmp19 = tmp17 * tmp18
    tmp20 = tmp19 * tmp8
    tmp21 = tmp10 - tmp20
    tmp22 = tmp14 * tmp21
    tmp23 = tmp12 + tmp22
    tmp26 = tl.full([XBLOCK], 1760, tl.int32)
    tmp27 = tmp15 + tmp26
    tmp28 = tmp15 < 0
    tmp29 = tl.where(tmp28, tmp27, tmp15)
    tl.device_assert(((0 <= tmp29) & (tmp29 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp29 < 1760")
    tmp31 = tl.full([XBLOCK], 1680, tl.int32)
    tmp32 = tmp2 + tmp31
    tmp33 = tmp2 < 0
    tmp34 = tl.where(tmp33, tmp32, tmp2)
    tl.device_assert(((0 <= tmp34) & (tmp34 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp34 < 1680")
    tmp36 = tl.load(in_ptr3 + (tmp34 + 1680*tmp29), xmask, eviction_policy='evict_last')
    tmp37 = tmp36.to(tl.float64)
    tmp38 = tmp25 * tmp37
    tmp39 = tmp23 + tmp38
    tmp42 = tmp41 * tmp10
    tmp43 = tmp39 + tmp42
    tmp46 = tmp45 * tmp11
    tmp49 = tmp48 * tmp21
    tmp50 = tmp46 + tmp49
    tmp53 = tmp52 * tmp37
    tmp54 = tmp50 + tmp53
    tmp57 = tmp56 * tmp10
    tmp58 = tmp54 + tmp57
    tmp59 = tl_math.abs(tmp43)
    tmp60 = tl.full([1], 1e-12, tl.float64)
    tmp61 = tmp59 > tmp60
    tmp62 = tl.where(tmp61, tmp43, tmp10)
    tmp63 = (tmp58 / tmp62)
    tmp66 = tmp65 * tmp11
    tmp69 = tmp68 * tmp21
    tmp70 = tmp66 + tmp69
    tmp73 = tmp72 * tmp37
    tmp74 = tmp70 + tmp73
    tmp77 = tmp76 * tmp10
    tmp78 = tmp74 + tmp77
    tmp79 = (tmp78 / tmp62)
    tmp82 = tmp81 * tmp11
    tmp85 = tmp84 * tmp21
    tmp86 = tmp82 + tmp85
    tmp89 = tmp88 * tmp37
    tmp90 = tmp86 + tmp89
    tmp93 = tmp92 * tmp10
    tmp94 = tmp90 + tmp93
    tmp95 = (tmp94 / tmp62)
    tmp96 = tmp5 + tmp10
    tmp97 = tmp96 * tmp6
    tmp98 = tmp97 * tmp8
    tmp99 = tmp98 - tmp10
    tmp100 = tmp45 * tmp99
    tmp101 = tmp100 + tmp49
    tmp102 = tmp101 + tmp53
    tmp103 = tmp102 + tmp57
    tmp104 = tmp17 + tmp10
    tmp105 = tmp104 * tmp18
    tmp106 = tmp105 * tmp8
    tmp107 = tmp10 - tmp106
    tmp108 = tmp48 * tmp107
    tmp109 = tmp46 + tmp108
    tmp110 = tmp109 + tmp53
    tmp111 = tmp110 + tmp57
    tmp112 = tmp65 * tmp99
    tmp113 = tmp112 + tmp69
    tmp114 = tmp113 + tmp73
    tmp115 = tmp114 + tmp77
    tmp116 = tmp68 * tmp107
    tmp117 = tmp66 + tmp116
    tmp118 = tmp117 + tmp73
    tmp119 = tmp118 + tmp77
    tmp120 = tmp81 * tmp99
    tmp121 = tmp120 + tmp85
    tmp122 = tmp121 + tmp89
    tmp123 = tmp122 + tmp93
    tmp124 = tmp84 * tmp107
    tmp125 = tmp82 + tmp124
    tmp126 = tmp125 + tmp89
    tmp127 = tmp126 + tmp93
    tmp128 = tmp1 * tmp99
    tmp129 = tmp128 + tmp22
    tmp130 = tmp129 + tmp38
    tmp131 = tmp130 + tmp42
    tmp132 = tmp14 * tmp107
    tmp133 = tmp12 + tmp132
    tmp134 = tmp133 + tmp38
    tmp135 = tmp134 + tmp42
    tmp138 = tmp137 * tmp63
    tmp141 = tmp140 * tmp79
    tmp142 = tmp138 + tmp141
    tmp145 = tmp144 * tmp95
    tmp146 = tmp142 + tmp145
    tmp149 = (tmp43 / tmp62)
    tmp150 = tmp148 * tmp149
    tmp151 = tmp146 + tmp150
    tmp154 = tmp153 * tmp63
    tmp157 = tmp156 * tmp79
    tmp158 = tmp154 + tmp157
    tmp161 = tmp160 * tmp95
    tmp162 = tmp158 + tmp161
    tmp165 = tmp164 * tmp149
    tmp166 = tmp162 + tmp165
    tmp167 = tl_math.abs(tmp151)
    tmp168 = tmp167 > tmp60
    tmp169 = tl.where(tmp168, tmp151, tmp10)
    tmp170 = (tmp166 / tmp169)
    tmp173 = tmp172 * tmp63
    tmp176 = tmp175 * tmp79
    tmp177 = tmp173 + tmp176
    tmp180 = tmp179 * tmp95
    tmp181 = tmp177 + tmp180
    tmp184 = tmp183 * tmp149
    tmp185 = tmp181 + tmp184
    tmp186 = (tmp185 / tmp169)
    tmp189 = tmp188 * tmp63
    tmp192 = tmp191 * tmp79
    tmp193 = tmp189 + tmp192
    tmp196 = tmp195 * tmp95
    tmp197 = tmp193 + tmp196
    tmp200 = tmp199 * tmp149
    tmp201 = tmp197 + tmp200
    tmp202 = (tmp201 / tmp169)
    tmp203 = tl_math.abs(tmp131)
    tmp204 = tmp203 > tmp60
    tmp205 = tl.where(tmp204, tmp131, tmp10)
    tmp206 = (tmp103 / tmp205)
    tmp207 = tmp137 * tmp206
    tmp208 = (tmp115 / tmp205)
    tmp209 = tmp140 * tmp208
    tmp210 = tmp207 + tmp209
    tmp211 = (tmp123 / tmp205)
    tmp212 = tmp144 * tmp211
    tmp213 = tmp210 + tmp212
    tmp214 = (tmp131 / tmp205)
    tmp215 = tmp148 * tmp214
    tmp216 = tmp213 + tmp215
    tmp217 = tmp153 * tmp206
    tmp218 = tmp156 * tmp208
    tmp219 = tmp217 + tmp218
    tmp220 = tmp160 * tmp211
    tmp221 = tmp219 + tmp220
    tmp222 = tmp164 * tmp214
    tmp223 = tmp221 + tmp222
    tmp224 = tl_math.abs(tmp216)
    tmp225 = tmp224 > tmp60
    tmp226 = tl.where(tmp225, tmp216, tmp10)
    tmp227 = (tmp223 / tmp226)
    tmp228 = tmp172 * tmp206
    tmp229 = tmp175 * tmp208
    tmp230 = tmp228 + tmp229
    tmp231 = tmp179 * tmp211
    tmp232 = tmp230 + tmp231
    tmp233 = tmp183 * tmp214
    tmp234 = tmp232 + tmp233
    tmp235 = (tmp234 / tmp226)
    tmp236 = tmp188 * tmp206
    tmp237 = tmp191 * tmp208
    tmp238 = tmp236 + tmp237
    tmp239 = tmp195 * tmp211
    tmp240 = tmp238 + tmp239
    tmp241 = tmp199 * tmp214
    tmp242 = tmp240 + tmp241
    tmp243 = (tmp242 / tmp226)
    tmp244 = tl_math.abs(tmp135)
    tmp245 = tmp244 > tmp60
    tmp246 = tl.where(tmp245, tmp135, tmp10)
    tmp247 = (tmp111 / tmp246)
    tmp248 = tmp137 * tmp247
    tmp249 = (tmp119 / tmp246)
    tmp250 = tmp140 * tmp249
    tmp251 = tmp248 + tmp250
    tmp252 = (tmp127 / tmp246)
    tmp253 = tmp144 * tmp252
    tmp254 = tmp251 + tmp253
    tmp255 = (tmp135 / tmp246)
    tmp256 = tmp148 * tmp255
    tmp257 = tmp254 + tmp256
    tmp258 = tmp153 * tmp247
    tmp259 = tmp156 * tmp249
    tmp260 = tmp258 + tmp259
    tmp261 = tmp160 * tmp252
    tmp262 = tmp260 + tmp261
    tmp263 = tmp164 * tmp255
    tmp264 = tmp262 + tmp263
    tmp265 = tl_math.abs(tmp257)
    tmp266 = tmp265 > tmp60
    tmp267 = tl.where(tmp266, tmp257, tmp10)
    tmp268 = (tmp264 / tmp267)
    tmp269 = tmp172 * tmp247
    tmp270 = tmp175 * tmp249
    tmp271 = tmp269 + tmp270
    tmp272 = tmp179 * tmp252
    tmp273 = tmp271 + tmp272
    tmp274 = tmp183 * tmp255
    tmp275 = tmp273 + tmp274
    tmp276 = (tmp275 / tmp267)
    tmp277 = tmp188 * tmp247
    tmp278 = tmp191 * tmp249
    tmp279 = tmp277 + tmp278
    tmp280 = tmp195 * tmp252
    tmp281 = tmp279 + tmp280
    tmp282 = tmp199 * tmp255
    tmp283 = tmp281 + tmp282
    tmp284 = (tmp283 / tmp267)
    tl.store(out_ptr13 + (x0), tmp170, xmask)
    tl.store(out_ptr14 + (x0), tmp186, xmask)
    tl.store(out_ptr15 + (x0), tmp202, xmask)
    tl.store(out_ptr17 + (x0), tmp227, xmask)
    tl.store(out_ptr18 + (x0), tmp235, xmask)
    tl.store(out_ptr19 + (x0), tmp243, xmask)
    tl.store(out_ptr21 + (x0), tmp268, xmask)
    tl.store(out_ptr22 + (x0), tmp276, xmask)
    tl.store(out_ptr23 + (x0), tmp284, xmask)
''', device_str='cuda')


# kernel path: /data2/syq/stereo-oidn-seven-comparison-20261022/inductor/lg/clgmu2eqkl53qjptoxaohjnlxexubc6eeeow4yl7njk4te2uzieg.py
# Topologically Sorted Source Nodes: [getitem, tw, mul_102, mul_103, add_76, mul_104, add_77, ones_like_3, mul_105, add_78, mul_106, mul_107, add_79, mul_108, add_80, mul_109, add_81, mul_110, mul_111, add_82, mul_112, add_83, mul_113, add_84, mul_114, mul_115, add_85, mul_116, add_86, mul_117, den, isfinite, ge, and_, lt, and__1, isfinite_1, all_1, and__2, sub_4, norm, sub_7, norm_1, fp, isfinite_4, all_4], Original ATen: [aten.index, aten._to_copy, aten.mul, aten.add, aten.ones_like, aten.eq, aten.abs, aten.ne, aten.ge, aten.bitwise_and, aten.lt, aten.all, aten.sub, aten.linalg_vector_norm, aten.maximum]
# Source node to ATen node mapping:
#   add_76 => add_76
#   add_77 => add_77
#   add_78 => add_78
#   add_79 => add_79
#   add_80 => add_80
#   add_81 => add_81
#   add_82 => add_82
#   add_83 => add_83
#   add_84 => add_84
#   add_85 => add_85
#   add_86 => add_86
#   all_1 => any_1, logical_not, logical_not_1
#   all_4 => any_4, logical_not_6, logical_not_7
#   and_ => bitwise_and
#   and__1 => bitwise_and_1
#   and__2 => bitwise_and_2
#   den => add_87
#   fp => maximum
#   ge => ge
#   getitem => index
#   isfinite => abs_7, eq, mul_102, ne
#   isfinite_1 => abs_8, eq_1, mul_103, ne_1
#   isfinite_4 => abs_13, eq_4, mul_122, ne_4
#   lt => lt
#   mul_102 => mul_105
#   mul_103 => mul_106
#   mul_104 => mul_107
#   mul_105 => mul_108
#   mul_106 => mul_109
#   mul_107 => mul_110
#   mul_108 => mul_111
#   mul_109 => mul_112
#   mul_110 => mul_113
#   mul_111 => mul_114
#   mul_112 => mul_115
#   mul_113 => mul_116
#   mul_114 => mul_117
#   mul_115 => mul_118
#   mul_116 => mul_119
#   mul_117 => mul_120
#   norm => pow_1, pow_2, sum_1
#   norm_1 => pow_3, pow_4, sum_2
#   ones_like_3 => full_default_9
#   sub_4 => sub_4
#   sub_7 => sub_7
#   tw => convert_element_type_5
# Graph fragment:
#   %index : [num_users=7] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1, [%arg1_1, %arg2_1]), kwargs = {})
#   %convert_element_type_5 : [num_users=7] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view, torch.float32), kwargs = {})
#   %mul_105 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_198, %getitem), kwargs = {})
#   %mul_106 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_200, %getitem_1), kwargs = {})
#   %add_76 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_105, %mul_106), kwargs = {})
#   %mul_107 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_202, %getitem_2), kwargs = {})
#   %add_77 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_76, %mul_107), kwargs = {})
#   %full_default_9 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_108 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_204, %full_default_9), kwargs = {})
#   %add_78 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_77, %mul_108), kwargs = {})
#   %mul_109 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_206, %getitem), kwargs = {})
#   %mul_110 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_208, %getitem_1), kwargs = {})
#   %add_79 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_109, %mul_110), kwargs = {})
#   %mul_111 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_210, %getitem_2), kwargs = {})
#   %add_80 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_79, %mul_111), kwargs = {})
#   %mul_112 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_212, %full_default_9), kwargs = {})
#   %add_81 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_80, %mul_112), kwargs = {})
#   %mul_113 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_214, %getitem), kwargs = {})
#   %mul_114 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_216, %getitem_1), kwargs = {})
#   %add_82 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_113, %mul_114), kwargs = {})
#   %mul_115 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_218, %getitem_2), kwargs = {})
#   %add_83 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_82, %mul_115), kwargs = {})
#   %mul_116 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_220, %full_default_9), kwargs = {})
#   %add_84 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_83, %mul_116), kwargs = {})
#   %mul_117 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_222, %getitem), kwargs = {})
#   %mul_118 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_224, %getitem_1), kwargs = {})
#   %add_85 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_117, %mul_118), kwargs = {})
#   %mul_119 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_226, %getitem_2), kwargs = {})
#   %add_86 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_85, %mul_119), kwargs = {})
#   %mul_120 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_228, %full_default_9), kwargs = {})
#   %add_87 : [num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_86, %mul_120), kwargs = {})
#   %eq : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index, %index), kwargs = {})
#   %abs_7 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%index,), kwargs = {})
#   %ne : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_7, inf), kwargs = {})
#   %mul_102 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq, %ne), kwargs = {})
#   %ge : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%index, 0), kwargs = {})
#   %bitwise_and : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%mul_102, %ge), kwargs = {})
#   %lt : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%index, 1), kwargs = {})
#   %bitwise_and_1 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and, %lt), kwargs = {})
#   %eq_1 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%view, %view), kwargs = {})
#   %abs_8 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%view,), kwargs = {})
#   %ne_1 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_8, inf), kwargs = {})
#   %mul_103 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_1, %ne_1), kwargs = {})
#   %logical_not : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_103,), kwargs = {})
#   %any_1 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not, 0), kwargs = {})
#   %logical_not_1 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_1,), kwargs = {})
#   %bitwise_and_2 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_1, %logical_not_1), kwargs = {})
#   %sub_4 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_1, %view), kwargs = {})
#   %pow_1 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_4, 2), kwargs = {})
#   %sum_1 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_1, [0]), kwargs = {})
#   %pow_2 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_1, 0.5), kwargs = {})
#   %sub_7 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_2, %view), kwargs = {})
#   %pow_3 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_7, 2), kwargs = {})
#   %sum_2 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_3, [0]), kwargs = {})
#   %pow_4 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_2, 0.5), kwargs = {})
#   %maximum : [num_users=4] = call_function[target=torch.ops.aten.maximum.default](args = (%pow_2, %pow_4), kwargs = {})
#   %eq_4 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%convert_element_type_5, %convert_element_type_5), kwargs = {})
#   %abs_13 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%convert_element_type_5,), kwargs = {})
#   %ne_4 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_13, inf), kwargs = {})
#   %mul_122 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_4, %ne_4), kwargs = {})
#   %logical_not_6 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_122,), kwargs = {})
#   %any_4 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_6, 0), kwargs = {})
#   %logical_not_7 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_4,), kwargs = {})
triton_poi_fused__to_copy_abs_add_all_bitwise_and_eq_ge_index_linalg_vector_norm_lt_maximum_mul_ne_ones_like_sub_1 = async_compile.triton('triton_poi_fused__to_copy_abs_add_all_bitwise_and_eq_ge_index_linalg_vector_norm_lt_maximum_mul_ne_ones_like_sub_1', '''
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
''', device_str='cuda')


# kernel path: /data2/syq/stereo-oidn-seven-comparison-20261022/inductor/zy/czy5ksepohed3go6hkgzdjyj4pubipgzohz5ue5t76noujpi3exr.py
# Topologically Sorted Source Nodes: [isfinite_3], Original ATen: [aten.eq, aten.abs, aten.ne, aten.mul]
# Source node to ATen node mapping:
#   isfinite_3 => abs_11, eq_3, mul_121, ne_3
# Graph fragment:
#   %eq_3 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%view_4, %view_4), kwargs = {})
#   %abs_11 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%view_4,), kwargs = {})
#   %ne_3 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_11, inf), kwargs = {})
#   %mul_121 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_3, %ne_3), kwargs = {})
triton_poi_fused_abs_eq_mul_ne_2 = async_compile.triton('triton_poi_fused_abs_eq_mul_ne_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'in_ptr2': '*fp64', 'in_ptr3': '*fp64', 'out_ptr0': '*i1', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=84, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_abs_eq_mul_ne_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 4, 'num_reduction': 0, 'backend_hash': '29F2B9B886C58616D2BB0E915E350E62F3834460A30F937A653E082AAE8DE289', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'tiling_scores': {'x': 25132800}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_abs_eq_mul_ne_2(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 739200
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex // 420
    x0 = (xindex % 420)
    x1 = ((xindex // 420) % 440)
    x2 = xindex // 184800
    x4 = (xindex % 184800)
    tmp0 = x3
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 440, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0 + 420*(x1 + 440*x2)), tmp4 & xmask, other=0.0)
    tmp6 = tmp0 >= tmp3
    tmp7 = tl.full([1], 880, tl.int64)
    tmp8 = tmp0 < tmp7
    tmp9 = tmp6 & tmp8
    tmp10 = tl.load(in_ptr1 + (x0 + 420*((-440) + x1 + 440*x2)), tmp9 & xmask, other=0.0)
    tmp11 = tmp0 >= tmp7
    tmp12 = tl.full([1], 1320, tl.int64)
    tmp13 = tmp0 < tmp12
    tmp14 = tmp11 & tmp13
    tmp15 = tl.load(in_ptr2 + (x0 + 420*((-880) + x1 + 440*x2)), tmp14 & xmask, other=0.0)
    tmp16 = tmp0 >= tmp12
    tmp17 = tl.full([1], 1760, tl.int64)
    tmp18 = tmp0 < tmp17
    tmp19 = tl.load(in_ptr3 + (x0 + 420*((-1320) + x1 + 440*x2)), tmp16 & xmask, other=0.0)
    tmp20 = tl.where(tmp14, tmp15, tmp19)
    tmp21 = tl.where(tmp9, tmp10, tmp20)
    tmp22 = tl.where(tmp4, tmp5, tmp21)
    tmp23 = tmp22 == tmp22
    tmp24 = tl_math.abs(tmp22)
    tmp25 = tl.full([1], float("inf"), tl.float64)
    tmp26 = tmp24 != tmp25
    tmp27 = tmp23 & tmp26
    tl.store(out_ptr0 + (x4 + 184832*x2), tmp27, xmask)
''', device_str='cuda')


# kernel path: /data2/syq/stereo-oidn-seven-comparison-20261022/inductor/5h/c5h3naeawhixvb4owg3pzk3h7bfzd4bzkfdght4imfy2piiaqpof.py
# Topologically Sorted Source Nodes: [mul_118, add_88, px, nan_to_num, sub_9, floor, bx, mul_120, add_89, sub_8, py, nan_to_num_1, sub_10, floor_1, by, isfinite_2, and__3, gt_6, valid, all_2, gt_8, and__5, abs_8, le, all_3, and__6, ge_1, and__7, le_1, and__8, projvalid, and__18, ix, ge_2, lt_1, and__10, iy, ge_3, and__11, lt_2, inside, and__19, sy, sx, getitem_125, double_6, x_1, truediv_29, mul_127, sub_17, mul_129, double_7, y_1, truediv_30, mul_128, sub_18, mul_130, add_96, double_8, mul_131, add_97, ones_like_4, mul_132, t_21, mul_141, mul_142, add_105, mul_143, add_106, mul_144, t_24, abs_9, gt_9, where_7, truediv_31, mul_145, mul_133, mul_134, add_99, mul_135, add_100, mul_136, t_22, truediv_32, mul_146, add_108, mul_137, mul_138, add_102, mul_139, add_103, mul_140, t_23, truediv_33, mul_147, add_109, truediv_34, mul_148, t_25, mul_157, mul_158, add_117, mul_159, add_118, mul_160, add_119, abs_10, gt_10, where_8, truediv_35, mul_149, mul_150, add_111, mul_151, add_112, mul_152, t_26, truediv_36, mul_153, mul_154, add_114, mul_155, add_115, mul_156, t_27, truediv_37, add_120, truediv_38, mul_161, sub_19, mul_163, truediv_39, mul_162, sub_20, mul_164, add_121, double_9, mul_165, add_122, ones_like_5, mul_166, t_28, mul_175, mul_176, add_130, mul_177, add_131, mul_178, t_31, abs_11, gt_11, where_9, truediv_40, mul_179, mul_167, mul_168, add_124, mul_169, add_125, mul_170, t_29, truediv_41, mul_180, add_133, mul_171, mul_172, add_127, mul_173, add_128, mul_174, t_30, truediv_42, mul_181, add_134, truediv_43, mul_182, t_32, mul_191, mul_192, add_142, mul_193, add_143, mul_194, add_144, abs_12, gt_12, where_10, truediv_44, mul_183, mul_184, add_136, mul_185, add_137, mul_186, t_33, truediv_45, mul_187, mul_188, add_139, mul_189, add_140, mul_190, t_34, truediv_46, truediv_47, mul_195, sub_22, mul_197, add_145, truediv_48, mul_196, sub_23, mul_198, add_146, double_10, mul_199, add_147, ones_like_6, mul_200, t_35, mul_209, mul_210, add_155, mul_211, add_156, mul_212, t_38, abs_13, gt_13, where_11, truediv_49, mul_213, mul_201, mul_202, add_149, mul_203, add_150, mul_204, t_36, truediv_50, mul_214, add_158, mul_205, mul_206, add_152, mul_207, add_153, mul_208, t_37, truediv_51, mul_215, add_159, truediv_52, mul_216, t_39, mul_225, mul_226, add_167, mul_227, add_168, mul_228, add_169, abs_14, gt_14, where_12, truediv_53, mul_217, mul_218, add_161, mul_219, add_162, mul_220, t_40, truediv_54, mul_221, mul_222, add_164, mul_223, add_165, mul_224, t_41, truediv_55, and__35, ix_1, ge_6, lt_4, and__27, iy_1, ge_7, and__28, lt_5, inside_1, and__36, sy_1, sx_1, and__52, ix_2, ge_10, lt_7, and__44, iy_2, ge_11, and__45, lt_8, inside_2, and__53, sy_2, sx_2, and__69, ix_3, ge_14, lt_10, and__61, iy_3, ge_15, and__62, lt_11, inside_3, and__70, sy_3, sx_3, getitem_437, double_21, x_4, truediv_122, mul_445, sub_53, mul_447, double_22, y_4, truediv_123, mul_446, sub_54, mul_448, add_333, double_23, mul_449, add_334, ones_like_13, mul_450, t_84, mul_459, mul_460, add_342, mul_461, add_343, mul_462, t_87, mul_451, mul_452, add_336, mul_453, add_337, mul_454, t_85, mul_455, mul_456, add_339, mul_457, add_340, mul_458, t_86, add_357, truediv_131, mul_479, sub_55, mul_481, truediv_132, mul_480, sub_56, mul_482, add_358, double_24, mul_483, add_359, ones_like_14, mul_484, t_91, mul_493, mul_494, add_367, mul_495, add_368, mul_496, t_94, mul_485, mul_486, add_361, mul_487, add_362, mul_488, t_92, mul_489, mul_490, add_364, mul_491, add_365, mul_492, t_93, truediv_140, mul_513, sub_58, mul_515, add_382, truediv_141, mul_514, sub_59, mul_516, add_383, double_25, mul_517, add_384, ones_like_15, mul_518, t_98, mul_527, mul_528, add_392, mul_529, add_393, mul_530, t_101, mul_519, mul_520, add_386, mul_521, add_387, mul_522, t_99, mul_523, mul_524, add_389, mul_525, add_390, mul_526, t_100], Original ATen: [aten.mul, aten.add, aten.nan_to_num, aten.sub, aten.floor, aten._to_copy, aten.rsub, aten.eq, aten.abs, aten.ne, aten.bitwise_and, aten.gt, aten.all, aten.le, aten.ge, aten.lt, aten.clamp, aten.index, aten.div, aten.ones_like, aten.scalar_tensor, aten.where]
# Source node to ATen node mapping:
#   abs_10 => abs_15
#   abs_11 => abs_16
#   abs_12 => abs_17
#   abs_13 => abs_18
#   abs_14 => abs_19
#   abs_8 => abs_12
#   abs_9 => abs_14
#   add_100 => add_100
#   add_102 => add_102
#   add_103 => add_103
#   add_105 => add_105
#   add_106 => add_106
#   add_108 => add_108
#   add_109 => add_109
#   add_111 => add_111
#   add_112 => add_112
#   add_114 => add_114
#   add_115 => add_115
#   add_117 => add_117
#   add_118 => add_118
#   add_119 => add_119
#   add_120 => add_120
#   add_121 => add_121
#   add_122 => add_122
#   add_124 => add_124
#   add_125 => add_125
#   add_127 => add_127
#   add_128 => add_128
#   add_130 => add_130
#   add_131 => add_131
#   add_133 => add_133
#   add_134 => add_134
#   add_136 => add_136
#   add_137 => add_137
#   add_139 => add_139
#   add_140 => add_140
#   add_142 => add_142
#   add_143 => add_143
#   add_144 => add_144
#   add_145 => add_145
#   add_146 => add_146
#   add_147 => add_147
#   add_149 => add_149
#   add_150 => add_150
#   add_152 => add_152
#   add_153 => add_153
#   add_155 => add_155
#   add_156 => add_156
#   add_158 => add_158
#   add_159 => add_159
#   add_161 => add_161
#   add_162 => add_162
#   add_164 => add_164
#   add_165 => add_165
#   add_167 => add_167
#   add_168 => add_168
#   add_169 => add_169
#   add_333 => add_333
#   add_334 => add_334
#   add_336 => add_336
#   add_337 => add_337
#   add_339 => add_339
#   add_340 => add_340
#   add_342 => add_342
#   add_343 => add_343
#   add_357 => add_357
#   add_358 => add_358
#   add_359 => add_359
#   add_361 => add_361
#   add_362 => add_362
#   add_364 => add_364
#   add_365 => add_365
#   add_367 => add_367
#   add_368 => add_368
#   add_382 => add_382
#   add_383 => add_383
#   add_384 => add_384
#   add_386 => add_386
#   add_387 => add_387
#   add_389 => add_389
#   add_390 => add_390
#   add_392 => add_392
#   add_393 => add_393
#   add_88 => add_88
#   add_89 => add_89
#   add_96 => add_96
#   add_97 => add_97
#   add_99 => add_99
#   all_2 => any_2, logical_not_2, logical_not_3
#   all_3 => any_3, logical_not_4, logical_not_5
#   and__10 => bitwise_and_10
#   and__11 => bitwise_and_11
#   and__18 => bitwise_and_18
#   and__19 => bitwise_and_19
#   and__27 => bitwise_and_27
#   and__28 => bitwise_and_28
#   and__3 => bitwise_and_3
#   and__35 => bitwise_and_35
#   and__36 => bitwise_and_36
#   and__44 => bitwise_and_44
#   and__45 => bitwise_and_45
#   and__5 => bitwise_and_5
#   and__52 => bitwise_and_52
#   and__53 => bitwise_and_53
#   and__6 => bitwise_and_6
#   and__61 => bitwise_and_61
#   and__62 => bitwise_and_62
#   and__69 => bitwise_and_69
#   and__7 => bitwise_and_7
#   and__70 => bitwise_and_70
#   and__8 => bitwise_and_8
#   bx => convert_element_type_8
#   by => convert_element_type_9
#   double_10 => convert_element_type_14
#   double_21 => convert_element_type_34
#   double_22 => convert_element_type_35
#   double_23 => convert_element_type_36
#   double_24 => convert_element_type_37
#   double_25 => convert_element_type_38
#   double_6 => convert_element_type_10
#   double_7 => convert_element_type_11
#   double_8 => convert_element_type_12
#   double_9 => convert_element_type_13
#   floor => floor
#   floor_1 => floor_1
#   ge_1 => ge_1
#   ge_10 => ge_10
#   ge_11 => ge_11
#   ge_14 => ge_14
#   ge_15 => ge_15
#   ge_2 => ge_2
#   ge_3 => ge_3
#   ge_6 => ge_6
#   ge_7 => ge_7
#   getitem_125 => index_2
#   getitem_437 => index_20
#   gt_10 => gt_10
#   gt_11 => gt_11
#   gt_12 => gt_12
#   gt_13 => gt_13
#   gt_14 => gt_14
#   gt_6 => gt_6
#   gt_8 => gt_8
#   gt_9 => gt_9
#   inside => bitwise_and_12
#   inside_1 => bitwise_and_29
#   inside_2 => bitwise_and_46
#   inside_3 => bitwise_and_63
#   isfinite_2 => abs_9, eq_2, mul_104, ne_2
#   ix => add_92
#   ix_1 => add_171
#   ix_2 => add_250
#   ix_3 => add_329
#   iy => add_93
#   iy_1 => add_172
#   iy_2 => add_251
#   iy_3 => add_330
#   le => le
#   le_1 => le_1
#   lt_1 => lt_1
#   lt_10 => lt_10
#   lt_11 => lt_11
#   lt_2 => lt_2
#   lt_4 => lt_4
#   lt_5 => lt_5
#   lt_7 => lt_7
#   lt_8 => lt_8
#   mul_118 => mul_123
#   mul_120 => mul_125
#   mul_127 => mul_132
#   mul_128 => mul_133
#   mul_129 => mul_134
#   mul_130 => mul_135
#   mul_131 => mul_136
#   mul_132 => mul_137
#   mul_133 => mul_138
#   mul_134 => mul_139
#   mul_135 => mul_140
#   mul_136 => mul_141
#   mul_137 => mul_142
#   mul_138 => mul_143
#   mul_139 => mul_144
#   mul_140 => mul_145
#   mul_141 => mul_146
#   mul_142 => mul_147
#   mul_143 => mul_148
#   mul_144 => mul_149
#   mul_145 => mul_150
#   mul_146 => mul_151
#   mul_147 => mul_152
#   mul_148 => mul_153
#   mul_149 => mul_154
#   mul_150 => mul_155
#   mul_151 => mul_156
#   mul_152 => mul_157
#   mul_153 => mul_158
#   mul_154 => mul_159
#   mul_155 => mul_160
#   mul_156 => mul_161
#   mul_157 => mul_162
#   mul_158 => mul_163
#   mul_159 => mul_164
#   mul_160 => mul_165
#   mul_161 => mul_166
#   mul_162 => mul_167
#   mul_163 => mul_168
#   mul_164 => mul_169
#   mul_165 => mul_170
#   mul_166 => mul_171
#   mul_167 => mul_172
#   mul_168 => mul_173
#   mul_169 => mul_174
#   mul_170 => mul_175
#   mul_171 => mul_176
#   mul_172 => mul_177
#   mul_173 => mul_178
#   mul_174 => mul_179
#   mul_175 => mul_180
#   mul_176 => mul_181
#   mul_177 => mul_182
#   mul_178 => mul_183
#   mul_179 => mul_184
#   mul_180 => mul_185
#   mul_181 => mul_186
#   mul_182 => mul_187
#   mul_183 => mul_188
#   mul_184 => mul_189
#   mul_185 => mul_190
#   mul_186 => mul_191
#   mul_187 => mul_192
#   mul_188 => mul_193
#   mul_189 => mul_194
#   mul_190 => mul_195
#   mul_191 => mul_196
#   mul_192 => mul_197
#   mul_193 => mul_198
#   mul_194 => mul_199
#   mul_195 => mul_200
#   mul_196 => mul_201
#   mul_197 => mul_202
#   mul_198 => mul_203
#   mul_199 => mul_204
#   mul_200 => mul_205
#   mul_201 => mul_206
#   mul_202 => mul_207
#   mul_203 => mul_208
#   mul_204 => mul_209
#   mul_205 => mul_210
#   mul_206 => mul_211
#   mul_207 => mul_212
#   mul_208 => mul_213
#   mul_209 => mul_214
#   mul_210 => mul_215
#   mul_211 => mul_216
#   mul_212 => mul_217
#   mul_213 => mul_218
#   mul_214 => mul_219
#   mul_215 => mul_220
#   mul_216 => mul_221
#   mul_217 => mul_222
#   mul_218 => mul_223
#   mul_219 => mul_224
#   mul_220 => mul_225
#   mul_221 => mul_226
#   mul_222 => mul_227
#   mul_223 => mul_228
#   mul_224 => mul_229
#   mul_225 => mul_230
#   mul_226 => mul_231
#   mul_227 => mul_232
#   mul_228 => mul_233
#   mul_445 => mul_459
#   mul_446 => mul_460
#   mul_447 => mul_461
#   mul_448 => mul_462
#   mul_449 => mul_463
#   mul_450 => mul_464
#   mul_451 => mul_465
#   mul_452 => mul_466
#   mul_453 => mul_467
#   mul_454 => mul_468
#   mul_455 => mul_469
#   mul_456 => mul_470
#   mul_457 => mul_471
#   mul_458 => mul_472
#   mul_459 => mul_473
#   mul_460 => mul_474
#   mul_461 => mul_475
#   mul_462 => mul_476
#   mul_479 => mul_493
#   mul_480 => mul_494
#   mul_481 => mul_495
#   mul_482 => mul_496
#   mul_483 => mul_497
#   mul_484 => mul_498
#   mul_485 => mul_499
#   mul_486 => mul_500
#   mul_487 => mul_501
#   mul_488 => mul_502
#   mul_489 => mul_503
#   mul_490 => mul_504
#   mul_491 => mul_505
#   mul_492 => mul_506
#   mul_493 => mul_507
#   mul_494 => mul_508
#   mul_495 => mul_509
#   mul_496 => mul_510
#   mul_513 => mul_527
#   mul_514 => mul_528
#   mul_515 => mul_529
#   mul_516 => mul_530
#   mul_517 => mul_531
#   mul_518 => mul_532
#   mul_519 => mul_533
#   mul_520 => mul_534
#   mul_521 => mul_535
#   mul_522 => mul_536
#   mul_523 => mul_537
#   mul_524 => mul_538
#   mul_525 => mul_539
#   mul_526 => mul_540
#   mul_527 => mul_541
#   mul_528 => mul_542
#   mul_529 => mul_543
#   mul_530 => mul_544
#   nan_to_num => eq_5, eq_6, full_default_11, full_default_12, full_default_13, isnan, where_7, where_8, where_9
#   nan_to_num_1 => eq_7, eq_8, full_default_14, full_default_15, full_default_16, isnan_1, where_10, where_11, where_12
#   ones_like_13 => full_default_57
#   ones_like_14 => full_default_60
#   ones_like_15 => full_default_63
#   ones_like_4 => full_default_18
#   ones_like_5 => full_default_21
#   ones_like_6 => full_default_24
#   projvalid => bitwise_and_9
#   px => mul_124
#   py => mul_126
#   sub_10 => sub_10
#   sub_17 => sub_17
#   sub_18 => sub_18
#   sub_19 => sub_19
#   sub_20 => sub_20
#   sub_22 => sub_22
#   sub_23 => sub_23
#   sub_53 => sub_53
#   sub_54 => sub_54
#   sub_55 => sub_55
#   sub_56 => sub_56
#   sub_58 => sub_58
#   sub_59 => sub_59
#   sub_8 => sub_8
#   sub_9 => sub_9
#   sx => clamp_max, clamp_min_2
#   sx_1 => clamp_max_5, clamp_min_8
#   sx_2 => clamp_max_10, clamp_min_14
#   sx_3 => clamp_max_15, clamp_min_20
#   sy => clamp_max_1, clamp_min_3
#   sy_1 => clamp_min_9
#   sy_2 => clamp_min_15
#   sy_3 => clamp_max_16, clamp_min_21
#   t_100 => add_391
#   t_101 => add_394
#   t_21 => add_98
#   t_22 => add_101
#   t_23 => add_104
#   t_24 => add_107
#   t_25 => add_110
#   t_26 => add_113
#   t_27 => add_116
#   t_28 => add_123
#   t_29 => add_126
#   t_30 => add_129
#   t_31 => add_132
#   t_32 => add_135
#   t_33 => add_138
#   t_34 => add_141
#   t_35 => add_148
#   t_36 => add_151
#   t_37 => add_154
#   t_38 => add_157
#   t_39 => add_160
#   t_40 => add_163
#   t_41 => add_166
#   t_84 => add_335
#   t_85 => add_338
#   t_86 => add_341
#   t_87 => add_344
#   t_91 => add_360
#   t_92 => add_363
#   t_93 => add_366
#   t_94 => add_369
#   t_98 => add_385
#   t_99 => add_388
#   truediv_122 => div_122
#   truediv_123 => div_123
#   truediv_131 => div_131
#   truediv_132 => div_132
#   truediv_140 => div_140
#   truediv_141 => div_141
#   truediv_29 => div_29
#   truediv_30 => div_30
#   truediv_31 => div_31
#   truediv_32 => div_32
#   truediv_33 => div_33
#   truediv_34 => div_34
#   truediv_35 => div_35
#   truediv_36 => div_36
#   truediv_37 => div_37
#   truediv_38 => div_38
#   truediv_39 => div_39
#   truediv_40 => div_40
#   truediv_41 => div_41
#   truediv_42 => div_42
#   truediv_43 => div_43
#   truediv_44 => div_44
#   truediv_45 => div_45
#   truediv_46 => div_46
#   truediv_47 => div_47
#   truediv_48 => div_48
#   truediv_49 => div_49
#   truediv_50 => div_50
#   truediv_51 => div_51
#   truediv_52 => div_52
#   truediv_53 => div_53
#   truediv_54 => div_54
#   truediv_55 => div_55
#   valid => bitwise_and_4
#   where_10 => full_default_23, where_16
#   where_11 => full_default_25, where_17
#   where_12 => full_default_26, where_18
#   where_7 => full_default_19, where_13
#   where_8 => full_default_20, where_14
#   where_9 => full_default_22, where_15
#   x_1 => add_94
#   x_4 => add_331
#   y_1 => add_95
#   y_4 => add_332
# Graph fragment:
#   %mul_123 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_231, 0.5), kwargs = {})
#   %add_88 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_123, 0.5), kwargs = {})
#   %mul_124 : [num_users=5] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_88, 1680), kwargs = {})
#   %eq_6 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_124, inf), kwargs = {})
#   %full_default_13 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_5 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_124, -inf), kwargs = {})
#   %full_default_12 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan : [num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%mul_124,), kwargs = {})
#   %full_default_11 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_7 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan, %full_default_11, %mul_124), kwargs = {})
#   %where_8 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_5, %full_default_12, %where_7), kwargs = {})
#   %where_9 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_6, %full_default_13, %where_8), kwargs = {})
#   %sub_9 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_9, 0.5), kwargs = {})
#   %floor : [num_users=1] = call_function[target=torch.ops.aten.floor.default](args = (%sub_9,), kwargs = {})
#   %convert_element_type_8 : [num_users=5] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%floor, torch.int64), kwargs = {})
#   %mul_125 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_232, 0.5), kwargs = {})
#   %add_89 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_125, 0.5), kwargs = {})
#   %sub_8 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %add_89), kwargs = {})
#   %mul_126 : [num_users=5] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, 1760), kwargs = {})
#   %eq_8 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_126, inf), kwargs = {})
#   %full_default_16 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_7 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_126, -inf), kwargs = {})
#   %full_default_15 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan_1 : [num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%mul_126,), kwargs = {})
#   %full_default_14 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_10 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan_1, %full_default_14, %mul_126), kwargs = {})
#   %where_11 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_7, %full_default_15, %where_10), kwargs = {})
#   %where_12 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_8, %full_default_16, %where_11), kwargs = {})
#   %sub_10 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_12, 0.5), kwargs = {})
#   %floor_1 : [num_users=1] = call_function[target=torch.ops.aten.floor.default](args = (%sub_10,), kwargs = {})
#   %convert_element_type_9 : [num_users=5] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%floor_1, torch.int64), kwargs = {})
#   %eq_2 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%maximum, %maximum), kwargs = {})
#   %abs_9 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%maximum,), kwargs = {})
#   %ne_2 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_9, inf), kwargs = {})
#   %mul_104 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_2, %ne_2), kwargs = {})
#   %bitwise_and_3 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_2, %mul_104), kwargs = {})
#   %gt_6 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%maximum, 1e-10), kwargs = {})
#   %bitwise_and_4 : [num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_3, %gt_6), kwargs = {})
#   %logical_not_2 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_121,), kwargs = {})
#   %any_2 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_2, 0), kwargs = {})
#   %logical_not_3 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_2,), kwargs = {})
#   %gt_8 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%add_87, 0), kwargs = {})
#   %bitwise_and_5 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%logical_not_3, %gt_8), kwargs = {})
#   %abs_12 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%slice_1,), kwargs = {})
#   %le : [num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_12, 1), kwargs = {})
#   %logical_not_4 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le,), kwargs = {})
#   %any_3 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_4, 0), kwargs = {})
#   %logical_not_5 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_3,), kwargs = {})
#   %bitwise_and_6 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_5, %logical_not_5), kwargs = {})
#   %ge_1 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%select_229, 0), kwargs = {})
#   %bitwise_and_7 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_6, %ge_1), kwargs = {})
#   %le_1 : [num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%select_230, 1), kwargs = {})
#   %bitwise_and_8 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_7, %le_1), kwargs = {})
#   %bitwise_and_9 : [num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_8, %logical_not_7), kwargs = {})
#   %bitwise_and_18 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_4, %bitwise_and_9), kwargs = {})
#   %add_92 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_8, 0), kwargs = {})
#   %ge_2 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%add_92, 0), kwargs = {})
#   %lt_1 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%add_92, 1680), kwargs = {})
#   %bitwise_and_10 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge_2, %lt_1), kwargs = {})
#   %add_93 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_9, 0), kwargs = {})
#   %ge_3 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%add_93, 0), kwargs = {})
#   %bitwise_and_11 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_10, %ge_3), kwargs = {})
#   %lt_2 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%add_93, 1760), kwargs = {})
#   %bitwise_and_12 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_11, %lt_2), kwargs = {})
#   %bitwise_and_19 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_18, %bitwise_and_12), kwargs = {})
#   %clamp_min_3 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_93, 0), kwargs = {})
#   %clamp_max_1 : [num_users=5] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_3, 1759), kwargs = {})
#   %clamp_min_2 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_92, 0), kwargs = {})
#   %clamp_max : [num_users=5] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_2, 1679), kwargs = {})
#   %index_2 : [num_users=7] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_235, [%clamp_max_1, %clamp_max]), kwargs = {})
#   %convert_element_type_10 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%clamp_max, torch.float64), kwargs = {})
#   %add_94 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_10, 0.5), kwargs = {})
#   %div_29 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_94, 1680), kwargs = {})
#   %mul_132 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_29, 2), kwargs = {})
#   %sub_17 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_132, 1), kwargs = {})
#   %mul_134 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_239, %sub_17), kwargs = {})
#   %convert_element_type_11 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%clamp_max_1, torch.float64), kwargs = {})
#   %add_95 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_11, 0.5), kwargs = {})
#   %div_30 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_95, 1760), kwargs = {})
#   %mul_133 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_30, 2), kwargs = {})
#   %sub_18 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_133), kwargs = {})
#   %mul_135 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_241, %sub_18), kwargs = {})
#   %add_96 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_134, %mul_135), kwargs = {})
#   %convert_element_type_12 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_2, torch.float64), kwargs = {})
#   %mul_136 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_243, %convert_element_type_12), kwargs = {})
#   %add_97 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_96, %mul_136), kwargs = {})
#   %full_default_18 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_137 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_245, %full_default_18), kwargs = {})
#   %add_98 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_97, %mul_137), kwargs = {})
#   %mul_146 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_263, %sub_17), kwargs = {})
#   %mul_147 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_265, %sub_18), kwargs = {})
#   %add_105 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_146, %mul_147), kwargs = {})
#   %mul_148 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_267, %convert_element_type_12), kwargs = {})
#   %add_106 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_105, %mul_148), kwargs = {})
#   %mul_149 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_269, %full_default_18), kwargs = {})
#   %add_107 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_106, %mul_149), kwargs = {})
#   %abs_14 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_107,), kwargs = {})
#   %gt_9 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_14, 1e-12), kwargs = {})
#   %full_default_19 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_13 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_9, %add_107, %full_default_19), kwargs = {})
#   %div_31 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_98, %where_13), kwargs = {})
#   %mul_150 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_271, %div_31), kwargs = {})
#   %mul_138 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_247, %sub_17), kwargs = {})
#   %mul_139 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_249, %sub_18), kwargs = {})
#   %add_99 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_138, %mul_139), kwargs = {})
#   %mul_140 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_251, %convert_element_type_12), kwargs = {})
#   %add_100 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_99, %mul_140), kwargs = {})
#   %mul_141 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_253, %full_default_18), kwargs = {})
#   %add_101 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_100, %mul_141), kwargs = {})
#   %div_32 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_101, %where_13), kwargs = {})
#   %mul_151 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_273, %div_32), kwargs = {})
#   %add_108 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_150, %mul_151), kwargs = {})
#   %mul_142 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_255, %sub_17), kwargs = {})
#   %mul_143 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_257, %sub_18), kwargs = {})
#   %add_102 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_142, %mul_143), kwargs = {})
#   %mul_144 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_259, %convert_element_type_12), kwargs = {})
#   %add_103 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_102, %mul_144), kwargs = {})
#   %mul_145 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_261, %full_default_18), kwargs = {})
#   %add_104 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_103, %mul_145), kwargs = {})
#   %div_33 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_104, %where_13), kwargs = {})
#   %mul_152 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_275, %div_33), kwargs = {})
#   %add_109 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_108, %mul_152), kwargs = {})
#   %div_34 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_107, %where_13), kwargs = {})
#   %mul_153 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_277, %div_34), kwargs = {})
#   %add_110 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_109, %mul_153), kwargs = {})
#   %mul_162 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_295, %div_31), kwargs = {})
#   %mul_163 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_297, %div_32), kwargs = {})
#   %add_117 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_162, %mul_163), kwargs = {})
#   %mul_164 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_299, %div_33), kwargs = {})
#   %add_118 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_117, %mul_164), kwargs = {})
#   %mul_165 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_301, %div_34), kwargs = {})
#   %add_119 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_118, %mul_165), kwargs = {})
#   %abs_15 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_119,), kwargs = {})
#   %gt_10 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_15, 1e-12), kwargs = {})
#   %full_default_20 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_14 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_10, %add_119, %full_default_20), kwargs = {})
#   %div_35 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_110, %where_14), kwargs = {})
#   %mul_154 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_279, %div_31), kwargs = {})
#   %mul_155 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_281, %div_32), kwargs = {})
#   %add_111 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_154, %mul_155), kwargs = {})
#   %mul_156 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_283, %div_33), kwargs = {})
#   %add_112 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_111, %mul_156), kwargs = {})
#   %mul_157 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_285, %div_34), kwargs = {})
#   %add_113 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_112, %mul_157), kwargs = {})
#   %div_36 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_113, %where_14), kwargs = {})
#   %mul_158 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_287, %div_31), kwargs = {})
#   %mul_159 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_289, %div_32), kwargs = {})
#   %add_114 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_158, %mul_159), kwargs = {})
#   %mul_160 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_291, %div_33), kwargs = {})
#   %add_115 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_114, %mul_160), kwargs = {})
#   %mul_161 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_293, %div_34), kwargs = {})
#   %add_116 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_115, %mul_161), kwargs = {})
#   %div_37 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_116, %where_14), kwargs = {})
#   %add_120 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_94, 1), kwargs = {})
#   %div_38 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_120, 1680), kwargs = {})
#   %mul_166 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_38, 2), kwargs = {})
#   %sub_19 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_166, 1), kwargs = {})
#   %mul_168 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_303, %sub_19), kwargs = {})
#   %div_39 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_95, 1760), kwargs = {})
#   %mul_167 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_39, 2), kwargs = {})
#   %sub_20 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_167), kwargs = {})
#   %mul_169 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_305, %sub_20), kwargs = {})
#   %add_121 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_168, %mul_169), kwargs = {})
#   %convert_element_type_13 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_2, torch.float64), kwargs = {})
#   %mul_170 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_307, %convert_element_type_13), kwargs = {})
#   %add_122 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_121, %mul_170), kwargs = {})
#   %full_default_21 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_171 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_309, %full_default_21), kwargs = {})
#   %add_123 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_122, %mul_171), kwargs = {})
#   %mul_180 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_327, %sub_19), kwargs = {})
#   %mul_181 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_329, %sub_20), kwargs = {})
#   %add_130 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_180, %mul_181), kwargs = {})
#   %mul_182 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_331, %convert_element_type_13), kwargs = {})
#   %add_131 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_130, %mul_182), kwargs = {})
#   %mul_183 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_333, %full_default_21), kwargs = {})
#   %add_132 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_131, %mul_183), kwargs = {})
#   %abs_16 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_132,), kwargs = {})
#   %gt_11 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_16, 1e-12), kwargs = {})
#   %full_default_22 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_15 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_11, %add_132, %full_default_22), kwargs = {})
#   %div_40 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_123, %where_15), kwargs = {})
#   %mul_184 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_335, %div_40), kwargs = {})
#   %mul_172 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_311, %sub_19), kwargs = {})
#   %mul_173 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_313, %sub_20), kwargs = {})
#   %add_124 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_172, %mul_173), kwargs = {})
#   %mul_174 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_315, %convert_element_type_13), kwargs = {})
#   %add_125 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_124, %mul_174), kwargs = {})
#   %mul_175 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_317, %full_default_21), kwargs = {})
#   %add_126 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_125, %mul_175), kwargs = {})
#   %div_41 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_126, %where_15), kwargs = {})
#   %mul_185 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_337, %div_41), kwargs = {})
#   %add_133 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_184, %mul_185), kwargs = {})
#   %mul_176 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_319, %sub_19), kwargs = {})
#   %mul_177 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_321, %sub_20), kwargs = {})
#   %add_127 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_176, %mul_177), kwargs = {})
#   %mul_178 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_323, %convert_element_type_13), kwargs = {})
#   %add_128 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_127, %mul_178), kwargs = {})
#   %mul_179 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_325, %full_default_21), kwargs = {})
#   %add_129 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_128, %mul_179), kwargs = {})
#   %div_42 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_129, %where_15), kwargs = {})
#   %mul_186 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_339, %div_42), kwargs = {})
#   %add_134 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_133, %mul_186), kwargs = {})
#   %div_43 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_132, %where_15), kwargs = {})
#   %mul_187 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_341, %div_43), kwargs = {})
#   %add_135 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_134, %mul_187), kwargs = {})
#   %mul_196 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_359, %div_40), kwargs = {})
#   %mul_197 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_361, %div_41), kwargs = {})
#   %add_142 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_196, %mul_197), kwargs = {})
#   %mul_198 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_363, %div_42), kwargs = {})
#   %add_143 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_142, %mul_198), kwargs = {})
#   %mul_199 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_365, %div_43), kwargs = {})
#   %add_144 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_143, %mul_199), kwargs = {})
#   %abs_17 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_144,), kwargs = {})
#   %gt_12 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_17, 1e-12), kwargs = {})
#   %full_default_23 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_16 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_12, %add_144, %full_default_23), kwargs = {})
#   %div_44 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_135, %where_16), kwargs = {})
#   %mul_188 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_343, %div_40), kwargs = {})
#   %mul_189 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_345, %div_41), kwargs = {})
#   %add_136 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_188, %mul_189), kwargs = {})
#   %mul_190 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_347, %div_42), kwargs = {})
#   %add_137 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_136, %mul_190), kwargs = {})
#   %mul_191 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_349, %div_43), kwargs = {})
#   %add_138 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_137, %mul_191), kwargs = {})
#   %div_45 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_138, %where_16), kwargs = {})
#   %mul_192 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_351, %div_40), kwargs = {})
#   %mul_193 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_353, %div_41), kwargs = {})
#   %add_139 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_192, %mul_193), kwargs = {})
#   %mul_194 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_355, %div_42), kwargs = {})
#   %add_140 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_139, %mul_194), kwargs = {})
#   %mul_195 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_357, %div_43), kwargs = {})
#   %add_141 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_140, %mul_195), kwargs = {})
#   %div_46 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_141, %where_16), kwargs = {})
#   %div_47 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_94, 1680), kwargs = {})
#   %mul_200 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_47, 2), kwargs = {})
#   %sub_22 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_200, 1), kwargs = {})
#   %mul_202 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_367, %sub_22), kwargs = {})
#   %add_145 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_95, 1), kwargs = {})
#   %div_48 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_145, 1760), kwargs = {})
#   %mul_201 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_48, 2), kwargs = {})
#   %sub_23 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_201), kwargs = {})
#   %mul_203 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_369, %sub_23), kwargs = {})
#   %add_146 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_202, %mul_203), kwargs = {})
#   %convert_element_type_14 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_2, torch.float64), kwargs = {})
#   %mul_204 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_371, %convert_element_type_14), kwargs = {})
#   %add_147 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_146, %mul_204), kwargs = {})
#   %full_default_24 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_205 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_373, %full_default_24), kwargs = {})
#   %add_148 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_147, %mul_205), kwargs = {})
#   %mul_214 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_391, %sub_22), kwargs = {})
#   %mul_215 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_393, %sub_23), kwargs = {})
#   %add_155 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_214, %mul_215), kwargs = {})
#   %mul_216 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_395, %convert_element_type_14), kwargs = {})
#   %add_156 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_155, %mul_216), kwargs = {})
#   %mul_217 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_397, %full_default_24), kwargs = {})
#   %add_157 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_156, %mul_217), kwargs = {})
#   %abs_18 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_157,), kwargs = {})
#   %gt_13 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_18, 1e-12), kwargs = {})
#   %full_default_25 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_17 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_13, %add_157, %full_default_25), kwargs = {})
#   %div_49 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_148, %where_17), kwargs = {})
#   %mul_218 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_399, %div_49), kwargs = {})
#   %mul_206 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_375, %sub_22), kwargs = {})
#   %mul_207 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_377, %sub_23), kwargs = {})
#   %add_149 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_206, %mul_207), kwargs = {})
#   %mul_208 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_379, %convert_element_type_14), kwargs = {})
#   %add_150 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_149, %mul_208), kwargs = {})
#   %mul_209 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_381, %full_default_24), kwargs = {})
#   %add_151 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_150, %mul_209), kwargs = {})
#   %div_50 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_151, %where_17), kwargs = {})
#   %mul_219 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_401, %div_50), kwargs = {})
#   %add_158 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_218, %mul_219), kwargs = {})
#   %mul_210 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_383, %sub_22), kwargs = {})
#   %mul_211 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_385, %sub_23), kwargs = {})
#   %add_152 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_210, %mul_211), kwargs = {})
#   %mul_212 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_387, %convert_element_type_14), kwargs = {})
#   %add_153 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_152, %mul_212), kwargs = {})
#   %mul_213 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_389, %full_default_24), kwargs = {})
#   %add_154 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_153, %mul_213), kwargs = {})
#   %div_51 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_154, %where_17), kwargs = {})
#   %mul_220 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_403, %div_51), kwargs = {})
#   %add_159 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_158, %mul_220), kwargs = {})
#   %div_52 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_157, %where_17), kwargs = {})
#   %mul_221 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_405, %div_52), kwargs = {})
#   %add_160 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_159, %mul_221), kwargs = {})
#   %mul_230 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_423, %div_49), kwargs = {})
#   %mul_231 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_425, %div_50), kwargs = {})
#   %add_167 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_230, %mul_231), kwargs = {})
#   %mul_232 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_427, %div_51), kwargs = {})
#   %add_168 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_167, %mul_232), kwargs = {})
#   %mul_233 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_429, %div_52), kwargs = {})
#   %add_169 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_168, %mul_233), kwargs = {})
#   %abs_19 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_169,), kwargs = {})
#   %gt_14 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_19, 1e-12), kwargs = {})
#   %full_default_26 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_18 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_14, %add_169, %full_default_26), kwargs = {})
#   %div_53 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_160, %where_18), kwargs = {})
#   %mul_222 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_407, %div_49), kwargs = {})
#   %mul_223 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_409, %div_50), kwargs = {})
#   %add_161 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_222, %mul_223), kwargs = {})
#   %mul_224 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_411, %div_51), kwargs = {})
#   %add_162 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_161, %mul_224), kwargs = {})
#   %mul_225 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_413, %div_52), kwargs = {})
#   %add_163 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_162, %mul_225), kwargs = {})
#   %div_54 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_163, %where_18), kwargs = {})
#   %mul_226 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_415, %div_49), kwargs = {})
#   %mul_227 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_417, %div_50), kwargs = {})
#   %add_164 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_226, %mul_227), kwargs = {})
#   %mul_228 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_419, %div_51), kwargs = {})
#   %add_165 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_164, %mul_228), kwargs = {})
#   %mul_229 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_421, %div_52), kwargs = {})
#   %add_166 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_165, %mul_229), kwargs = {})
#   %div_55 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_166, %where_18), kwargs = {})
#   %bitwise_and_35 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_4, %bitwise_and_9), kwargs = {})
#   %add_171 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_8, 1), kwargs = {})
#   %ge_6 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%add_171, 0), kwargs = {})
#   %lt_4 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%add_171, 1680), kwargs = {})
#   %bitwise_and_27 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge_6, %lt_4), kwargs = {})
#   %add_172 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_9, 0), kwargs = {})
#   %ge_7 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%add_172, 0), kwargs = {})
#   %bitwise_and_28 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_27, %ge_7), kwargs = {})
#   %lt_5 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%add_172, 1760), kwargs = {})
#   %bitwise_and_29 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_28, %lt_5), kwargs = {})
#   %bitwise_and_36 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_35, %bitwise_and_29), kwargs = {})
#   %clamp_min_9 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_172, 0), kwargs = {})
#   %clamp_min_8 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_171, 0), kwargs = {})
#   %clamp_max_5 : [num_users=5] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_8, 1679), kwargs = {})
#   %bitwise_and_52 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_4, %bitwise_and_9), kwargs = {})
#   %add_250 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_8, 0), kwargs = {})
#   %ge_10 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%add_250, 0), kwargs = {})
#   %lt_7 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%add_250, 1680), kwargs = {})
#   %bitwise_and_44 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge_10, %lt_7), kwargs = {})
#   %add_251 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_9, 1), kwargs = {})
#   %ge_11 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%add_251, 0), kwargs = {})
#   %bitwise_and_45 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_44, %ge_11), kwargs = {})
#   %lt_8 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%add_251, 1760), kwargs = {})
#   %bitwise_and_46 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_45, %lt_8), kwargs = {})
#   %bitwise_and_53 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_52, %bitwise_and_46), kwargs = {})
#   %clamp_min_15 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_251, 0), kwargs = {})
#   %clamp_min_14 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_250, 0), kwargs = {})
#   %clamp_max_10 : [num_users=5] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_14, 1679), kwargs = {})
#   %bitwise_and_69 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_4, %bitwise_and_9), kwargs = {})
#   %add_329 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_8, 1), kwargs = {})
#   %ge_14 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%add_329, 0), kwargs = {})
#   %lt_10 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%add_329, 1680), kwargs = {})
#   %bitwise_and_61 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge_14, %lt_10), kwargs = {})
#   %add_330 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_9, 1), kwargs = {})
#   %ge_15 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%add_330, 0), kwargs = {})
#   %bitwise_and_62 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_61, %ge_15), kwargs = {})
#   %lt_11 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%add_330, 1760), kwargs = {})
#   %bitwise_and_63 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_62, %lt_11), kwargs = {})
#   %bitwise_and_70 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_69, %bitwise_and_63), kwargs = {})
#   %clamp_min_21 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_330, 0), kwargs = {})
#   %clamp_max_16 : [num_users=5] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_21, 1759), kwargs = {})
#   %clamp_min_20 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_329, 0), kwargs = {})
#   %clamp_max_15 : [num_users=5] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_20, 1679), kwargs = {})
#   %index_20 : [num_users=7] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_844, [%clamp_max_16, %clamp_max_15]), kwargs = {})
#   %convert_element_type_34 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%clamp_max_15, torch.float64), kwargs = {})
#   %add_331 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_34, 0.5), kwargs = {})
#   %div_122 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_331, 1680), kwargs = {})
#   %mul_459 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_122, 2), kwargs = {})
#   %sub_53 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_459, 1), kwargs = {})
#   %mul_461 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_848, %sub_53), kwargs = {})
#   %convert_element_type_35 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%clamp_max_16, torch.float64), kwargs = {})
#   %add_332 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_35, 0.5), kwargs = {})
#   %div_123 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_332, 1760), kwargs = {})
#   %mul_460 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_123, 2), kwargs = {})
#   %sub_54 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_460), kwargs = {})
#   %mul_462 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_850, %sub_54), kwargs = {})
#   %add_333 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_461, %mul_462), kwargs = {})
#   %convert_element_type_36 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_20, torch.float64), kwargs = {})
#   %mul_463 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_852, %convert_element_type_36), kwargs = {})
#   %add_334 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_333, %mul_463), kwargs = {})
#   %full_default_57 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_464 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_854, %full_default_57), kwargs = {})
#   %add_335 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_334, %mul_464), kwargs = {})
#   %mul_473 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_872, %sub_53), kwargs = {})
#   %mul_474 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_874, %sub_54), kwargs = {})
#   %add_342 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_473, %mul_474), kwargs = {})
#   %mul_475 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_876, %convert_element_type_36), kwargs = {})
#   %add_343 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_342, %mul_475), kwargs = {})
#   %mul_476 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_878, %full_default_57), kwargs = {})
#   %add_344 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_343, %mul_476), kwargs = {})
#   %mul_465 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_856, %sub_53), kwargs = {})
#   %mul_466 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_858, %sub_54), kwargs = {})
#   %add_336 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_465, %mul_466), kwargs = {})
#   %mul_467 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_860, %convert_element_type_36), kwargs = {})
#   %add_337 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_336, %mul_467), kwargs = {})
#   %mul_468 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_862, %full_default_57), kwargs = {})
#   %add_338 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_337, %mul_468), kwargs = {})
#   %mul_469 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_864, %sub_53), kwargs = {})
#   %mul_470 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_866, %sub_54), kwargs = {})
#   %add_339 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_469, %mul_470), kwargs = {})
#   %mul_471 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_868, %convert_element_type_36), kwargs = {})
#   %add_340 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_339, %mul_471), kwargs = {})
#   %mul_472 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_870, %full_default_57), kwargs = {})
#   %add_341 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_340, %mul_472), kwargs = {})
#   %add_357 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_331, 1), kwargs = {})
#   %div_131 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_357, 1680), kwargs = {})
#   %mul_493 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_131, 2), kwargs = {})
#   %sub_55 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_493, 1), kwargs = {})
#   %mul_495 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_912, %sub_55), kwargs = {})
#   %div_132 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_332, 1760), kwargs = {})
#   %mul_494 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_132, 2), kwargs = {})
#   %sub_56 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_494), kwargs = {})
#   %mul_496 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_914, %sub_56), kwargs = {})
#   %add_358 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_495, %mul_496), kwargs = {})
#   %convert_element_type_37 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_20, torch.float64), kwargs = {})
#   %mul_497 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_916, %convert_element_type_37), kwargs = {})
#   %add_359 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_358, %mul_497), kwargs = {})
#   %full_default_60 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_498 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_918, %full_default_60), kwargs = {})
#   %add_360 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_359, %mul_498), kwargs = {})
#   %mul_507 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_936, %sub_55), kwargs = {})
#   %mul_508 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_938, %sub_56), kwargs = {})
#   %add_367 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_507, %mul_508), kwargs = {})
#   %mul_509 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_940, %convert_element_type_37), kwargs = {})
#   %add_368 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_367, %mul_509), kwargs = {})
#   %mul_510 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_942, %full_default_60), kwargs = {})
#   %add_369 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_368, %mul_510), kwargs = {})
#   %mul_499 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_920, %sub_55), kwargs = {})
#   %mul_500 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_922, %sub_56), kwargs = {})
#   %add_361 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_499, %mul_500), kwargs = {})
#   %mul_501 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_924, %convert_element_type_37), kwargs = {})
#   %add_362 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_361, %mul_501), kwargs = {})
#   %mul_502 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_926, %full_default_60), kwargs = {})
#   %add_363 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_362, %mul_502), kwargs = {})
#   %mul_503 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_928, %sub_55), kwargs = {})
#   %mul_504 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_930, %sub_56), kwargs = {})
#   %add_364 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_503, %mul_504), kwargs = {})
#   %mul_505 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_932, %convert_element_type_37), kwargs = {})
#   %add_365 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_364, %mul_505), kwargs = {})
#   %mul_506 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_934, %full_default_60), kwargs = {})
#   %add_366 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_365, %mul_506), kwargs = {})
#   %div_140 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_331, 1680), kwargs = {})
#   %mul_527 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_140, 2), kwargs = {})
#   %sub_58 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_527, 1), kwargs = {})
#   %mul_529 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_976, %sub_58), kwargs = {})
#   %add_382 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_332, 1), kwargs = {})
#   %div_141 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_382, 1760), kwargs = {})
#   %mul_528 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_141, 2), kwargs = {})
#   %sub_59 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_528), kwargs = {})
#   %mul_530 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_978, %sub_59), kwargs = {})
#   %add_383 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_529, %mul_530), kwargs = {})
#   %convert_element_type_38 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_20, torch.float64), kwargs = {})
#   %mul_531 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_980, %convert_element_type_38), kwargs = {})
#   %add_384 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_383, %mul_531), kwargs = {})
#   %full_default_63 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_532 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_982, %full_default_63), kwargs = {})
#   %add_385 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_384, %mul_532), kwargs = {})
#   %mul_541 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1000, %sub_58), kwargs = {})
#   %mul_542 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1002, %sub_59), kwargs = {})
#   %add_392 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_541, %mul_542), kwargs = {})
#   %mul_543 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1004, %convert_element_type_38), kwargs = {})
#   %add_393 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_392, %mul_543), kwargs = {})
#   %mul_544 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1006, %full_default_63), kwargs = {})
#   %add_394 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_393, %mul_544), kwargs = {})
#   %mul_533 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_984, %sub_58), kwargs = {})
#   %mul_534 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_986, %sub_59), kwargs = {})
#   %add_386 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_533, %mul_534), kwargs = {})
#   %mul_535 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_988, %convert_element_type_38), kwargs = {})
#   %add_387 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_386, %mul_535), kwargs = {})
#   %mul_536 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_990, %full_default_63), kwargs = {})
#   %add_388 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_387, %mul_536), kwargs = {})
#   %mul_537 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_992, %sub_58), kwargs = {})
#   %mul_538 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_994, %sub_59), kwargs = {})
#   %add_389 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_537, %mul_538), kwargs = {})
#   %mul_539 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_996, %convert_element_type_38), kwargs = {})
#   %add_390 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_389, %mul_539), kwargs = {})
#   %mul_540 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_998, %full_default_63), kwargs = {})
#   %add_391 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_390, %mul_540), kwargs = {})
triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_div_eq_floor_ge_gt_index_le_lt_mul_nan_to_num_ne_ones_like_rsub_scalar_tensor_sub_where_3 = async_compile.triton('triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_div_eq_floor_ge_gt_index_le_lt_mul_nan_to_num_ne_ones_like_rsub_scalar_tensor_sub_where_3', '''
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
''', device_str='cuda')


# kernel path: /data2/syq/stereo-oidn-seven-comparison-20261022/inductor/yf/cyffkk2w7iouhnv7qvdgogh3qrsk6u2qrbojn7ucsiteqjmcb3nv.py
# Topologically Sorted Source Nodes: [tw, double_26, x_5, truediv_153, mul_551, sub_65, mul_553, double_27, y_5, truediv_154, mul_552, sub_66, mul_554, add_410, getitem_541, double_28, mul_555, add_411, ones_like_16, mul_556, t_105, mul_565, mul_566, add_419, mul_567, add_420, mul_568, t_108, abs_37, gt_45, where_35, truediv_155, mul_569, mul_557, mul_558, add_413, mul_559, add_414, mul_560, t_106, truediv_156, mul_570, add_422, mul_561, mul_562, add_416, mul_563, add_417, mul_564, t_107, truediv_157, mul_571, add_423, truediv_158, mul_572, t_109, mul_581, mul_582, add_431, mul_583, add_432, mul_584, add_433, abs_38, gt_46, where_36, truediv_159, mul_573, mul_574, add_425, mul_575, add_426, mul_576, t_110, truediv_160, mul_577, mul_578, add_428, mul_579, add_429, mul_580, t_111, truediv_161, getitem_125, isfinite_5, ge_4, and__13, lt_3, and__14, isfinite_6, all_5, and__15, sub_21, norm_3, sub_24, norm_4, fp_1, isfinite_7, and__16, gt_15, valid_1, and__20, getitem_227, getitem_228, eq, all_6, good, getitem_225, getitem_226, sub_25, rough, sw, sub_26, delta, getitem_329, getitem_330, sub_37, rough_1], Original ATen: [aten._to_copy, aten.add, aten.div, aten.mul, aten.sub, aten.rsub, aten.index, aten.ones_like, aten.abs, aten.gt, aten.scalar_tensor, aten.where, aten.eq, aten.ne, aten.ge, aten.bitwise_and, aten.lt, aten.all, aten.linalg_vector_norm, aten.maximum]
# Source node to ATen node mapping:
#   abs_37 => abs_54
#   abs_38 => abs_55
#   add_410 => add_410
#   add_411 => add_411
#   add_413 => add_413
#   add_414 => add_414
#   add_416 => add_416
#   add_417 => add_417
#   add_419 => add_419
#   add_420 => add_420
#   add_422 => add_422
#   add_423 => add_423
#   add_425 => add_425
#   add_426 => add_426
#   add_428 => add_428
#   add_429 => add_429
#   add_431 => add_431
#   add_432 => add_432
#   add_433 => add_433
#   all_5 => any_5, logical_not_8, logical_not_9
#   all_6 => any_6, logical_not_10, logical_not_11
#   and__13 => bitwise_and_13
#   and__14 => bitwise_and_14
#   and__15 => bitwise_and_15
#   and__16 => bitwise_and_16
#   and__20 => bitwise_and_20
#   delta => pow_13, pow_14, sum_8
#   double_26 => convert_element_type_42
#   double_27 => convert_element_type_43
#   double_28 => convert_element_type_44
#   eq => eq_12
#   fp_1 => maximum_1
#   ge_4 => ge_4
#   getitem_125 => index_2
#   getitem_225 => index_4
#   getitem_226 => index_5
#   getitem_227 => index_6
#   getitem_228 => index_7
#   getitem_329 => index_10
#   getitem_330 => index_11
#   getitem_541 => index_26
#   good => bitwise_and_21
#   gt_15 => gt_15
#   gt_45 => gt_45
#   gt_46 => gt_46
#   isfinite_5 => abs_20, eq_9, mul_234, ne_5
#   isfinite_6 => abs_21, eq_10, mul_235, ne_6
#   isfinite_7 => abs_22, eq_11, mul_236, ne_7
#   lt_3 => lt_3
#   mul_551 => mul_568
#   mul_552 => mul_569
#   mul_553 => mul_570
#   mul_554 => mul_571
#   mul_555 => mul_572
#   mul_556 => mul_573
#   mul_557 => mul_574
#   mul_558 => mul_575
#   mul_559 => mul_576
#   mul_560 => mul_577
#   mul_561 => mul_578
#   mul_562 => mul_579
#   mul_563 => mul_580
#   mul_564 => mul_581
#   mul_565 => mul_582
#   mul_566 => mul_583
#   mul_567 => mul_584
#   mul_568 => mul_585
#   mul_569 => mul_586
#   mul_570 => mul_587
#   mul_571 => mul_588
#   mul_572 => mul_589
#   mul_573 => mul_590
#   mul_574 => mul_591
#   mul_575 => mul_592
#   mul_576 => mul_593
#   mul_577 => mul_594
#   mul_578 => mul_595
#   mul_579 => mul_596
#   mul_580 => mul_597
#   mul_581 => mul_598
#   mul_582 => mul_599
#   mul_583 => mul_600
#   mul_584 => mul_601
#   norm_3 => pow_7, pow_8, sum_4
#   norm_4 => pow_10, pow_9, sum_5
#   ones_like_16 => full_default_70
#   rough => abs_23
#   rough_1 => abs_33
#   sub_21 => sub_21
#   sub_24 => sub_24
#   sub_25 => sub_25
#   sub_26 => sub_26
#   sub_37 => sub_37
#   sub_65 => sub_65
#   sub_66 => sub_66
#   sw => convert_element_type_15
#   t_105 => add_412
#   t_106 => add_415
#   t_107 => add_418
#   t_108 => add_421
#   t_109 => add_424
#   t_110 => add_427
#   t_111 => add_430
#   truediv_153 => div_153
#   truediv_154 => div_154
#   truediv_155 => div_155
#   truediv_156 => div_156
#   truediv_157 => div_157
#   truediv_158 => div_158
#   truediv_159 => div_159
#   truediv_160 => div_160
#   truediv_161 => div_161
#   tw => convert_element_type_5
#   valid_1 => bitwise_and_17
#   where_35 => full_default_71, where_53
#   where_36 => full_default_72, where_54
#   x_5 => add_408
#   y_5 => add_409
# Graph fragment:
#   %convert_element_type_5 : [num_users=7] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view, torch.float32), kwargs = {})
#   %convert_element_type_42 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg2_1, torch.float64), kwargs = {})
#   %add_408 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_42, 0.5), kwargs = {})
#   %div_153 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_408, 1680), kwargs = {})
#   %mul_568 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_153, 2), kwargs = {})
#   %sub_65 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_568, 1), kwargs = {})
#   %mul_570 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1051, %sub_65), kwargs = {})
#   %convert_element_type_43 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg1_1, torch.float64), kwargs = {})
#   %add_409 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_43, 0.5), kwargs = {})
#   %div_154 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_409, 1760), kwargs = {})
#   %mul_569 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_154, 2), kwargs = {})
#   %sub_66 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_569), kwargs = {})
#   %mul_571 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1053, %sub_66), kwargs = {})
#   %add_410 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_570, %mul_571), kwargs = {})
#   %index_26 : [num_users=7] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1047, [%arg1_1, %arg2_1]), kwargs = {})
#   %convert_element_type_44 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_26, torch.float64), kwargs = {})
#   %mul_572 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1055, %convert_element_type_44), kwargs = {})
#   %add_411 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_410, %mul_572), kwargs = {})
#   %full_default_70 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_573 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1057, %full_default_70), kwargs = {})
#   %add_412 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_411, %mul_573), kwargs = {})
#   %mul_582 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1075, %sub_65), kwargs = {})
#   %mul_583 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1077, %sub_66), kwargs = {})
#   %add_419 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_582, %mul_583), kwargs = {})
#   %mul_584 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1079, %convert_element_type_44), kwargs = {})
#   %add_420 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_419, %mul_584), kwargs = {})
#   %mul_585 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1081, %full_default_70), kwargs = {})
#   %add_421 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_420, %mul_585), kwargs = {})
#   %abs_54 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_421,), kwargs = {})
#   %gt_45 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_54, 1e-12), kwargs = {})
#   %full_default_71 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_53 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_45, %add_421, %full_default_71), kwargs = {})
#   %div_155 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_412, %where_53), kwargs = {})
#   %mul_586 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1083, %div_155), kwargs = {})
#   %mul_574 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1059, %sub_65), kwargs = {})
#   %mul_575 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1061, %sub_66), kwargs = {})
#   %add_413 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_574, %mul_575), kwargs = {})
#   %mul_576 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1063, %convert_element_type_44), kwargs = {})
#   %add_414 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_413, %mul_576), kwargs = {})
#   %mul_577 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1065, %full_default_70), kwargs = {})
#   %add_415 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_414, %mul_577), kwargs = {})
#   %div_156 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_415, %where_53), kwargs = {})
#   %mul_587 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1085, %div_156), kwargs = {})
#   %add_422 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_586, %mul_587), kwargs = {})
#   %mul_578 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1067, %sub_65), kwargs = {})
#   %mul_579 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1069, %sub_66), kwargs = {})
#   %add_416 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_578, %mul_579), kwargs = {})
#   %mul_580 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1071, %convert_element_type_44), kwargs = {})
#   %add_417 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_416, %mul_580), kwargs = {})
#   %mul_581 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1073, %full_default_70), kwargs = {})
#   %add_418 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_417, %mul_581), kwargs = {})
#   %div_157 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_418, %where_53), kwargs = {})
#   %mul_588 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1087, %div_157), kwargs = {})
#   %add_423 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_422, %mul_588), kwargs = {})
#   %div_158 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_421, %where_53), kwargs = {})
#   %mul_589 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1089, %div_158), kwargs = {})
#   %add_424 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_423, %mul_589), kwargs = {})
#   %mul_598 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1107, %div_155), kwargs = {})
#   %mul_599 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1109, %div_156), kwargs = {})
#   %add_431 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_598, %mul_599), kwargs = {})
#   %mul_600 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1111, %div_157), kwargs = {})
#   %add_432 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_431, %mul_600), kwargs = {})
#   %mul_601 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1113, %div_158), kwargs = {})
#   %add_433 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_432, %mul_601), kwargs = {})
#   %abs_55 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_433,), kwargs = {})
#   %gt_46 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_55, 1e-12), kwargs = {})
#   %full_default_72 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_54 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_46, %add_433, %full_default_72), kwargs = {})
#   %div_159 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_424, %where_54), kwargs = {})
#   %mul_590 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1091, %div_155), kwargs = {})
#   %mul_591 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1093, %div_156), kwargs = {})
#   %add_425 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_590, %mul_591), kwargs = {})
#   %mul_592 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1095, %div_157), kwargs = {})
#   %add_426 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_425, %mul_592), kwargs = {})
#   %mul_593 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1097, %div_158), kwargs = {})
#   %add_427 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_426, %mul_593), kwargs = {})
#   %div_160 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_427, %where_54), kwargs = {})
#   %mul_594 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1099, %div_155), kwargs = {})
#   %mul_595 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1101, %div_156), kwargs = {})
#   %add_428 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_594, %mul_595), kwargs = {})
#   %mul_596 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1103, %div_157), kwargs = {})
#   %add_429 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_428, %mul_596), kwargs = {})
#   %mul_597 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1105, %div_158), kwargs = {})
#   %add_430 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_429, %mul_597), kwargs = {})
#   %div_161 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_430, %where_54), kwargs = {})
#   %index_2 : [num_users=7] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_235, [%clamp_max_1, %clamp_max]), kwargs = {})
#   %eq_9 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_2, %index_2), kwargs = {})
#   %abs_20 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%index_2,), kwargs = {})
#   %ne_5 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_20, inf), kwargs = {})
#   %mul_234 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_9, %ne_5), kwargs = {})
#   %ge_4 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%index_2, 0), kwargs = {})
#   %bitwise_and_13 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%mul_234, %ge_4), kwargs = {})
#   %lt_3 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%index_2, 1), kwargs = {})
#   %bitwise_and_14 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_13, %lt_3), kwargs = {})
#   %eq_10 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%view_5, %view_5), kwargs = {})
#   %abs_21 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%view_5,), kwargs = {})
#   %ne_6 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_21, inf), kwargs = {})
#   %mul_235 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_10, %ne_6), kwargs = {})
#   %logical_not_8 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_235,), kwargs = {})
#   %any_5 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_8, 0), kwargs = {})
#   %logical_not_9 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_5,), kwargs = {})
#   %bitwise_and_15 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_14, %logical_not_9), kwargs = {})
#   %sub_21 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_6, %view_5), kwargs = {})
#   %pow_7 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_21, 2), kwargs = {})
#   %sum_4 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_7, [0]), kwargs = {})
#   %pow_8 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_4, 0.5), kwargs = {})
#   %sub_24 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_7, %view_5), kwargs = {})
#   %pow_9 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_24, 2), kwargs = {})
#   %sum_5 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_9, [0]), kwargs = {})
#   %pow_10 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_5, 0.5), kwargs = {})
#   %maximum_1 : [num_users=3] = call_function[target=torch.ops.aten.maximum.default](args = (%pow_8, %pow_10), kwargs = {})
#   %eq_11 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%maximum_1, %maximum_1), kwargs = {})
#   %abs_22 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%maximum_1,), kwargs = {})
#   %ne_7 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_22, inf), kwargs = {})
#   %mul_236 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_11, %ne_7), kwargs = {})
#   %bitwise_and_16 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_15, %mul_236), kwargs = {})
#   %gt_15 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%maximum_1, 1e-10), kwargs = {})
#   %bitwise_and_17 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_16, %gt_15), kwargs = {})
#   %bitwise_and_20 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_19, %bitwise_and_17), kwargs = {})
#   %index_6 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_435, [None, %clamp_max_1, %clamp_max]), kwargs = {})
#   %index_7 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_436, [None, %arg1_1, %arg2_1]), kwargs = {})
#   %eq_12 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_6, %index_7), kwargs = {})
#   %logical_not_10 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%eq_12,), kwargs = {})
#   %any_6 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_10, 0), kwargs = {})
#   %logical_not_11 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_6,), kwargs = {})
#   %bitwise_and_21 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_20, %logical_not_11), kwargs = {})
#   %index_4 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_432, [%clamp_max_1, %clamp_max]), kwargs = {})
#   %index_5 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_434, [%arg1_1, %arg2_1]), kwargs = {})
#   %sub_25 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_4, %index_5), kwargs = {})
#   %abs_23 : [num_users=2] = call_function[target=torch.ops.aten.abs.default](args = (%sub_25,), kwargs = {})
#   %convert_element_type_15 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_5, torch.float32), kwargs = {})
#   %sub_26 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type_15, %convert_element_type_5), kwargs = {})
#   %pow_13 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_26, 2), kwargs = {})
#   %sum_8 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_13, [0]), kwargs = {})
#   %pow_14 : [num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_8, 0.5), kwargs = {})
#   %index_10 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_635, [%clamp_max_6, %clamp_max_5]), kwargs = {})
#   %index_11 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_637, [%arg1_1, %arg2_1]), kwargs = {})
#   %sub_37 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_10, %index_11), kwargs = {})
#   %abs_33 : [num_users=2] = call_function[target=torch.ops.aten.abs.default](args = (%sub_37,), kwargs = {})
triton_poi_fused__to_copy_abs_add_all_bitwise_and_div_eq_ge_gt_index_linalg_vector_norm_lt_maximum_mul_ne_ones_like_rsub_scalar_tensor_sub_where_4 = async_compile.triton('triton_poi_fused__to_copy_abs_add_all_bitwise_and_div_eq_ge_gt_index_linalg_vector_norm_lt_maximum_mul_ne_ones_like_rsub_scalar_tensor_sub_where_4', '''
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
''', device_str='cuda')


# kernel path: /data2/syq/stereo-oidn-seven-comparison-20261022/inductor/uw/cuwjyd2ecx4ui5bpq5hopmmi2k7bqpal6lns22zwotxgxdad4yme.py
# Topologically Sorted Source Nodes: [mul_118, add_88, px, nan_to_num, sub_9, floor, bx, add_90, fx, sub_13, mul_120, add_89, sub_8, py, nan_to_num_1, sub_10, floor_1, by, add_91, fy, sub_14, weight, float_5, nan_to_num_2, sub_15, weight_1, float_8, nan_to_num_3, sub_16, weight_2, float_11, nan_to_num_4, weight_3, float_14, nan_to_num_5], Original ATen: [aten.mul, aten.add, aten.nan_to_num, aten.sub, aten.floor, aten._to_copy, aten.rsub]
# Source node to ATen node mapping:
#   add_88 => add_88
#   add_89 => add_89
#   add_90 => add_90
#   add_91 => add_91
#   bx => convert_element_type_8
#   by => convert_element_type_9
#   float_11 => convert_element_type_33
#   float_14 => convert_element_type_41
#   float_5 => convert_element_type_17
#   float_8 => convert_element_type_25
#   floor => floor
#   floor_1 => floor_1
#   fx => sub_11
#   fy => sub_12
#   mul_118 => mul_123
#   mul_120 => mul_125
#   nan_to_num => eq_5, eq_6, full_default_11, full_default_12, full_default_13, isnan, where_7, where_8, where_9
#   nan_to_num_1 => eq_7, eq_8, full_default_14, full_default_15, full_default_16, isnan_1, where_10, where_11, where_12
#   nan_to_num_2 => eq_13, eq_14, full_default_27, full_default_28, full_default_29, isnan_2, where_19, where_20, where_21
#   nan_to_num_3 => eq_19, eq_20, full_default_40, full_default_41, full_default_42, isnan_3, where_29, where_30, where_31
#   nan_to_num_4 => eq_25, eq_26, full_default_53, full_default_54, full_default_55, isnan_4, where_39, where_40, where_41
#   nan_to_num_5 => eq_31, eq_32, full_default_66, full_default_67, full_default_68, isnan_5, where_49, where_50, where_51
#   px => mul_124
#   py => mul_126
#   sub_10 => sub_10
#   sub_13 => sub_13
#   sub_14 => sub_14
#   sub_15 => sub_15
#   sub_16 => sub_16
#   sub_8 => sub_8
#   sub_9 => sub_9
#   weight => mul_128
#   weight_1 => mul_129
#   weight_2 => mul_130
#   weight_3 => mul_131
# Graph fragment:
#   %mul_123 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_231, 0.5), kwargs = {})
#   %add_88 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_123, 0.5), kwargs = {})
#   %mul_124 : [num_users=5] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_88, 1680), kwargs = {})
#   %eq_6 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_124, inf), kwargs = {})
#   %full_default_13 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_5 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_124, -inf), kwargs = {})
#   %full_default_12 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan : [num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%mul_124,), kwargs = {})
#   %full_default_11 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_7 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan, %full_default_11, %mul_124), kwargs = {})
#   %where_8 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_5, %full_default_12, %where_7), kwargs = {})
#   %where_9 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_6, %full_default_13, %where_8), kwargs = {})
#   %sub_9 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_9, 0.5), kwargs = {})
#   %floor : [num_users=1] = call_function[target=torch.ops.aten.floor.default](args = (%sub_9,), kwargs = {})
#   %convert_element_type_8 : [num_users=5] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%floor, torch.int64), kwargs = {})
#   %add_90 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_8, 0.5), kwargs = {})
#   %sub_11 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_124, %add_90), kwargs = {})
#   %sub_13 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %sub_11), kwargs = {})
#   %mul_125 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_232, 0.5), kwargs = {})
#   %add_89 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_125, 0.5), kwargs = {})
#   %sub_8 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %add_89), kwargs = {})
#   %mul_126 : [num_users=5] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, 1760), kwargs = {})
#   %eq_8 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_126, inf), kwargs = {})
#   %full_default_16 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_7 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_126, -inf), kwargs = {})
#   %full_default_15 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan_1 : [num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%mul_126,), kwargs = {})
#   %full_default_14 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_10 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan_1, %full_default_14, %mul_126), kwargs = {})
#   %where_11 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_7, %full_default_15, %where_10), kwargs = {})
#   %where_12 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_8, %full_default_16, %where_11), kwargs = {})
#   %sub_10 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_12, 0.5), kwargs = {})
#   %floor_1 : [num_users=1] = call_function[target=torch.ops.aten.floor.default](args = (%sub_10,), kwargs = {})
#   %convert_element_type_9 : [num_users=5] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%floor_1, torch.int64), kwargs = {})
#   %add_91 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_9, 0.5), kwargs = {})
#   %sub_12 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_126, %add_91), kwargs = {})
#   %sub_14 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %sub_12), kwargs = {})
#   %mul_128 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_13, %sub_14), kwargs = {})
#   %convert_element_type_17 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_128, torch.float32), kwargs = {})
#   %eq_14 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%convert_element_type_17, inf), kwargs = {})
#   %full_default_29 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_13 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%convert_element_type_17, -inf), kwargs = {})
#   %full_default_28 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan_2 : [num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%convert_element_type_17,), kwargs = {})
#   %full_default_27 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_19 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan_2, %full_default_27, %convert_element_type_17), kwargs = {})
#   %where_20 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_13, %full_default_28, %where_19), kwargs = {})
#   %where_21 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_14, %full_default_29, %where_20), kwargs = {})
#   %sub_15 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %sub_12), kwargs = {})
#   %mul_129 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_11, %sub_15), kwargs = {})
#   %convert_element_type_25 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_129, torch.float32), kwargs = {})
#   %eq_20 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%convert_element_type_25, inf), kwargs = {})
#   %full_default_42 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_19 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%convert_element_type_25, -inf), kwargs = {})
#   %full_default_41 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan_3 : [num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%convert_element_type_25,), kwargs = {})
#   %full_default_40 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_29 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan_3, %full_default_40, %convert_element_type_25), kwargs = {})
#   %where_30 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_19, %full_default_41, %where_29), kwargs = {})
#   %where_31 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_20, %full_default_42, %where_30), kwargs = {})
#   %sub_16 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %sub_11), kwargs = {})
#   %mul_130 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %sub_12), kwargs = {})
#   %convert_element_type_33 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_130, torch.float32), kwargs = {})
#   %eq_26 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%convert_element_type_33, inf), kwargs = {})
#   %full_default_55 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_25 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%convert_element_type_33, -inf), kwargs = {})
#   %full_default_54 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan_4 : [num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%convert_element_type_33,), kwargs = {})
#   %full_default_53 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_39 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan_4, %full_default_53, %convert_element_type_33), kwargs = {})
#   %where_40 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_25, %full_default_54, %where_39), kwargs = {})
#   %where_41 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_26, %full_default_55, %where_40), kwargs = {})
#   %mul_131 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_11, %sub_12), kwargs = {})
#   %convert_element_type_41 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_131, torch.float32), kwargs = {})
#   %eq_32 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%convert_element_type_41, inf), kwargs = {})
#   %full_default_68 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_31 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%convert_element_type_41, -inf), kwargs = {})
#   %full_default_67 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -3.4028234663852886e+38), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan_5 : [num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%convert_element_type_41,), kwargs = {})
#   %full_default_66 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_49 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan_5, %full_default_66, %convert_element_type_41), kwargs = {})
#   %where_50 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_31, %full_default_67, %where_49), kwargs = {})
#   %where_51 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_32, %full_default_68, %where_50), kwargs = {})
triton_poi_fused__to_copy_add_floor_mul_nan_to_num_rsub_sub_5 = async_compile.triton('triton_poi_fused__to_copy_add_floor_mul_nan_to_num_rsub_sub_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*fp64', 'out_ptr2': '*fp32', 'out_ptr3': '*fp32', 'out_ptr4': '*fp32', 'out_ptr5': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=84, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_add_floor_mul_nan_to_num_rsub_sub_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 3, 'num_reduction': 0, 'backend_hash': '29F2B9B886C58616D2BB0E915E350E62F3834460A30F937A653E082AAE8DE289', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'tiling_scores': {'x': 10348800}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_add_floor_mul_nan_to_num_rsub_sub_5(in_ptr0, in_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, xnumel, XBLOCK : tl.constexpr):
    xnumel = 184800
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask)
    tmp31 = tl.load(in_ptr0 + (184800 + x0), xmask)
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
    tmp26 = tmp25.to(tl.float32)
    tmp27 = 0.5
    tmp28 = tmp26 + tmp27
    tmp29 = tmp28.to(tl.float64)
    tmp30 = tmp12 - tmp29
    tmp32 = (tmp31 / tmp6)
    tmp33 = tmp32 * tmp8
    tmp34 = tmp33 + tmp8
    tmp35 = tmp5 - tmp34
    tmp36 = tl.full([1], 1760.0, tl.float64)
    tmp37 = tmp35 * tmp36
    tmp38 = tmp37 == tmp13
    tmp39 = tmp37 == tmp15
    tmp40 = libdevice.isnan(tmp37).to(tl.int1)
    tmp41 = tl.where(tmp40, tmp18, tmp37)
    tmp42 = tl.where(tmp39, tmp18, tmp41)
    tmp43 = tl.where(tmp38, tmp21, tmp42)
    tmp44 = tmp43 - tmp8
    tmp45 = libdevice.floor(tmp44)
    tmp46 = tmp45.to(tl.int64)
    tmp47 = tmp46.to(tl.float32)
    tmp48 = tmp47 + tmp27
    tmp49 = tmp5 - tmp30
    tmp50 = tmp48.to(tl.float64)
    tmp51 = tmp37 - tmp50
    tmp52 = tmp5 - tmp51
    tmp53 = tmp49 * tmp52
    tmp54 = tmp53.to(tl.float32)
    tmp55 = float("inf")
    tmp56 = tmp54 == tmp55
    tmp57 = float("-inf")
    tmp58 = tmp54 == tmp57
    tmp59 = libdevice.isnan(tmp54).to(tl.int1)
    tmp60 = 0.0
    tmp61 = tl.where(tmp59, tmp60, tmp54)
    tmp62 = -3.4028234663852886e+38
    tmp63 = tl.where(tmp58, tmp62, tmp61)
    tmp64 = 3.4028234663852886e+38
    tmp65 = tl.where(tmp56, tmp64, tmp63)
    tmp66 = tmp30 * tmp52
    tmp67 = tmp66.to(tl.float32)
    tmp68 = tmp67 == tmp55
    tmp69 = tmp67 == tmp57
    tmp70 = libdevice.isnan(tmp67).to(tl.int1)
    tmp71 = tl.where(tmp70, tmp60, tmp67)
    tmp72 = tl.where(tmp69, tmp62, tmp71)
    tmp73 = tl.where(tmp68, tmp64, tmp72)
    tmp74 = tmp49 * tmp51
    tmp75 = tmp74.to(tl.float32)
    tmp76 = tmp75 == tmp55
    tmp77 = tmp75 == tmp57
    tmp78 = libdevice.isnan(tmp75).to(tl.int1)
    tmp79 = tl.where(tmp78, tmp60, tmp75)
    tmp80 = tl.where(tmp77, tmp62, tmp79)
    tmp81 = tl.where(tmp76, tmp64, tmp80)
    tmp82 = tmp30 * tmp51
    tmp83 = tmp82.to(tl.float32)
    tmp84 = tmp83 == tmp55
    tmp85 = tmp83 == tmp57
    tmp86 = libdevice.isnan(tmp83).to(tl.int1)
    tmp87 = tl.where(tmp86, tmp60, tmp83)
    tmp88 = tl.where(tmp85, tmp62, tmp87)
    tmp89 = tl.where(tmp84, tmp64, tmp88)
    tl.store(out_ptr2 + (x0), tmp65, xmask)
    tl.store(out_ptr3 + (x0), tmp73, xmask)
    tl.store(out_ptr4 + (x0), tmp81, xmask)
    tl.store(out_ptr5 + (x0), tmp89, xmask)
''', device_str='cuda')


# kernel path: /data2/syq/stereo-oidn-seven-comparison-20261022/inductor/pm/cpmv7je6pz5mkvszbgyoh7eevavkg7mmd4yhqorzmgbyrfrydrdq.py
# Topologically Sorted Source Nodes: [sy_1, getitem_229, double_11, x_2, truediv_60, mul_233, sub_29, mul_235, double_12, y_2, truediv_61, mul_234, sub_30, mul_236, add_175, double_13, mul_237, add_176, ones_like_7, mul_238, t_42, mul_247, mul_248, add_184, mul_249, add_185, mul_250, t_45, abs_16, gt_18, where_14, truediv_62, mul_251, mul_239, mul_240, add_178, mul_241, add_179, mul_242, t_43, truediv_63, mul_252, add_187, mul_243, mul_244, add_181, mul_245, add_182, mul_246, t_44, truediv_64, mul_253, add_188, truediv_65, mul_254, t_46, mul_263, mul_264, add_196, mul_265, add_197, mul_266, add_198, abs_17, gt_19, where_15, truediv_66, mul_255, mul_256, add_190, mul_257, add_191, mul_258, t_47, truediv_67, mul_259, mul_260, add_193, mul_261, add_194, mul_262, t_48, truediv_68, add_199, truediv_69, mul_267, sub_31, mul_269, truediv_70, mul_268, sub_32, mul_270, add_200, double_14, mul_271, add_201, ones_like_8, mul_272, t_49, mul_281, mul_282, add_209, mul_283, add_210, mul_284, t_52, abs_18, gt_20, where_16, truediv_71, mul_285, mul_273, mul_274, add_203, mul_275, add_204, mul_276, t_50, truediv_72, mul_286, add_212, mul_277, mul_278, add_206, mul_279, add_207, mul_280, t_51, truediv_73, mul_287, add_213, truediv_74, mul_288, t_53, mul_297, mul_298, add_221, mul_299, add_222, mul_300, add_223, abs_19, gt_21, where_17, truediv_75, mul_289, mul_290, add_215, mul_291, add_216, mul_292, t_54, truediv_76, mul_293, mul_294, add_218, mul_295, add_219, mul_296, t_55, truediv_77, truediv_78, mul_301, sub_34, mul_303, add_224, truediv_79, mul_302, sub_35, mul_304, add_225, double_15, mul_305, add_226, ones_like_9, mul_306, t_56, mul_315, mul_316, add_234, mul_317, add_235, mul_318, t_59, abs_20, gt_22, where_18, truediv_80, mul_319, mul_307, mul_308, add_228, mul_309, add_229, mul_310, t_57, truediv_81, mul_320, add_237, mul_311, mul_312, add_231, mul_313, add_232, mul_314, t_58, truediv_82, mul_321, add_238, truediv_83, mul_322, t_60, mul_331, mul_332, add_246, mul_333, add_247, mul_334, add_248, abs_21, gt_23, where_19, truediv_84, mul_323, mul_324, add_240, mul_325, add_241, mul_326, t_61, truediv_85, mul_327, mul_328, add_243, mul_329, add_244, mul_330, t_62, truediv_86, sy_2, getitem_333, double_16, x_3, truediv_91, mul_339, sub_41, mul_341, double_17, y_3, truediv_92, mul_340, sub_42, mul_342, add_254, double_18, mul_343, add_255, ones_like_10, mul_344, t_63, mul_353, mul_354, add_263, mul_355, add_264, mul_356, t_66, abs_23, gt_27, where_21, truediv_93, mul_357, mul_345, mul_346, add_257, mul_347, add_258, mul_348, t_64, truediv_94, mul_358, add_266, mul_349, mul_350, add_260, mul_351, add_261, mul_352, t_65, truediv_95, mul_359, add_267, truediv_96, mul_360, t_67, mul_369, mul_370, add_275, mul_371, add_276, mul_372, add_277, abs_24, gt_28, where_22, truediv_97, mul_361, mul_362, add_269, mul_363, add_270, mul_364, t_68, truediv_98, mul_365, mul_366, add_272, mul_367, add_273, mul_368, t_69, truediv_99, add_278, truediv_100, mul_373, sub_43, mul_375, truediv_101, mul_374, sub_44, mul_376, add_279, double_19, mul_377, add_280, ones_like_11, mul_378, t_70, mul_387, mul_388, add_288, mul_389, add_289, mul_390, t_73, abs_25, gt_29, where_23, truediv_102, mul_391, mul_379, mul_380, add_282, mul_381, add_283, mul_382, t_71, truediv_103, mul_392, add_291, mul_383, mul_384, add_285, mul_385, add_286, mul_386, t_72, truediv_104, mul_393, add_292, truediv_105, mul_394, t_74, mul_403, mul_404, add_300, mul_405, add_301, mul_406, add_302, abs_26, gt_30, where_24, truediv_106, mul_395, mul_396, add_294, mul_397, add_295, mul_398, t_75, truediv_107, mul_399, mul_400, add_297, mul_401, add_298, mul_402, t_76, truediv_108, truediv_109, mul_407, sub_46, mul_409, add_303, truediv_110, mul_408, sub_47, mul_410, add_304, double_20, mul_411, add_305, ones_like_12, mul_412, t_77, mul_421, mul_422, add_313, mul_423, add_314, mul_424, t_80, abs_27, gt_31, where_25, truediv_111, mul_425, mul_413, mul_414, add_307, mul_415, add_308, mul_416, t_78, truediv_112, mul_426, add_316, mul_417, mul_418, add_310, mul_419, add_311, mul_420, t_79, truediv_113, mul_427, add_317, truediv_114, mul_428, t_81, mul_437, mul_438, add_325, mul_439, add_326, mul_440, add_327, abs_28, gt_32, where_26, truediv_115, mul_429, mul_430, add_319, mul_431, add_320, mul_432, t_82, truediv_116, mul_433, mul_434, add_322, mul_435, add_323, mul_436, t_83, truediv_117], Original ATen: [aten.clamp, aten.index, aten._to_copy, aten.add, aten.div, aten.mul, aten.sub, aten.rsub, aten.ones_like, aten.abs, aten.gt, aten.scalar_tensor, aten.where]
# Source node to ATen node mapping:
#   abs_16 => abs_24
#   abs_17 => abs_25
#   abs_18 => abs_26
#   abs_19 => abs_27
#   abs_20 => abs_28
#   abs_21 => abs_29
#   abs_23 => abs_34
#   abs_24 => abs_35
#   abs_25 => abs_36
#   abs_26 => abs_37
#   abs_27 => abs_38
#   abs_28 => abs_39
#   add_175 => add_175
#   add_176 => add_176
#   add_178 => add_178
#   add_179 => add_179
#   add_181 => add_181
#   add_182 => add_182
#   add_184 => add_184
#   add_185 => add_185
#   add_187 => add_187
#   add_188 => add_188
#   add_190 => add_190
#   add_191 => add_191
#   add_193 => add_193
#   add_194 => add_194
#   add_196 => add_196
#   add_197 => add_197
#   add_198 => add_198
#   add_199 => add_199
#   add_200 => add_200
#   add_201 => add_201
#   add_203 => add_203
#   add_204 => add_204
#   add_206 => add_206
#   add_207 => add_207
#   add_209 => add_209
#   add_210 => add_210
#   add_212 => add_212
#   add_213 => add_213
#   add_215 => add_215
#   add_216 => add_216
#   add_218 => add_218
#   add_219 => add_219
#   add_221 => add_221
#   add_222 => add_222
#   add_223 => add_223
#   add_224 => add_224
#   add_225 => add_225
#   add_226 => add_226
#   add_228 => add_228
#   add_229 => add_229
#   add_231 => add_231
#   add_232 => add_232
#   add_234 => add_234
#   add_235 => add_235
#   add_237 => add_237
#   add_238 => add_238
#   add_240 => add_240
#   add_241 => add_241
#   add_243 => add_243
#   add_244 => add_244
#   add_246 => add_246
#   add_247 => add_247
#   add_248 => add_248
#   add_254 => add_254
#   add_255 => add_255
#   add_257 => add_257
#   add_258 => add_258
#   add_260 => add_260
#   add_261 => add_261
#   add_263 => add_263
#   add_264 => add_264
#   add_266 => add_266
#   add_267 => add_267
#   add_269 => add_269
#   add_270 => add_270
#   add_272 => add_272
#   add_273 => add_273
#   add_275 => add_275
#   add_276 => add_276
#   add_277 => add_277
#   add_278 => add_278
#   add_279 => add_279
#   add_280 => add_280
#   add_282 => add_282
#   add_283 => add_283
#   add_285 => add_285
#   add_286 => add_286
#   add_288 => add_288
#   add_289 => add_289
#   add_291 => add_291
#   add_292 => add_292
#   add_294 => add_294
#   add_295 => add_295
#   add_297 => add_297
#   add_298 => add_298
#   add_300 => add_300
#   add_301 => add_301
#   add_302 => add_302
#   add_303 => add_303
#   add_304 => add_304
#   add_305 => add_305
#   add_307 => add_307
#   add_308 => add_308
#   add_310 => add_310
#   add_311 => add_311
#   add_313 => add_313
#   add_314 => add_314
#   add_316 => add_316
#   add_317 => add_317
#   add_319 => add_319
#   add_320 => add_320
#   add_322 => add_322
#   add_323 => add_323
#   add_325 => add_325
#   add_326 => add_326
#   add_327 => add_327
#   double_11 => convert_element_type_18
#   double_12 => convert_element_type_19
#   double_13 => convert_element_type_20
#   double_14 => convert_element_type_21
#   double_15 => convert_element_type_22
#   double_16 => convert_element_type_26
#   double_17 => convert_element_type_27
#   double_18 => convert_element_type_28
#   double_19 => convert_element_type_29
#   double_20 => convert_element_type_30
#   getitem_229 => index_8
#   getitem_333 => index_14
#   gt_18 => gt_18
#   gt_19 => gt_19
#   gt_20 => gt_20
#   gt_21 => gt_21
#   gt_22 => gt_22
#   gt_23 => gt_23
#   gt_27 => gt_27
#   gt_28 => gt_28
#   gt_29 => gt_29
#   gt_30 => gt_30
#   gt_31 => gt_31
#   gt_32 => gt_32
#   mul_233 => mul_241
#   mul_234 => mul_242
#   mul_235 => mul_243
#   mul_236 => mul_244
#   mul_237 => mul_245
#   mul_238 => mul_246
#   mul_239 => mul_247
#   mul_240 => mul_248
#   mul_241 => mul_249
#   mul_242 => mul_250
#   mul_243 => mul_251
#   mul_244 => mul_252
#   mul_245 => mul_253
#   mul_246 => mul_254
#   mul_247 => mul_255
#   mul_248 => mul_256
#   mul_249 => mul_257
#   mul_250 => mul_258
#   mul_251 => mul_259
#   mul_252 => mul_260
#   mul_253 => mul_261
#   mul_254 => mul_262
#   mul_255 => mul_263
#   mul_256 => mul_264
#   mul_257 => mul_265
#   mul_258 => mul_266
#   mul_259 => mul_267
#   mul_260 => mul_268
#   mul_261 => mul_269
#   mul_262 => mul_270
#   mul_263 => mul_271
#   mul_264 => mul_272
#   mul_265 => mul_273
#   mul_266 => mul_274
#   mul_267 => mul_275
#   mul_268 => mul_276
#   mul_269 => mul_277
#   mul_270 => mul_278
#   mul_271 => mul_279
#   mul_272 => mul_280
#   mul_273 => mul_281
#   mul_274 => mul_282
#   mul_275 => mul_283
#   mul_276 => mul_284
#   mul_277 => mul_285
#   mul_278 => mul_286
#   mul_279 => mul_287
#   mul_280 => mul_288
#   mul_281 => mul_289
#   mul_282 => mul_290
#   mul_283 => mul_291
#   mul_284 => mul_292
#   mul_285 => mul_293
#   mul_286 => mul_294
#   mul_287 => mul_295
#   mul_288 => mul_296
#   mul_289 => mul_297
#   mul_290 => mul_298
#   mul_291 => mul_299
#   mul_292 => mul_300
#   mul_293 => mul_301
#   mul_294 => mul_302
#   mul_295 => mul_303
#   mul_296 => mul_304
#   mul_297 => mul_305
#   mul_298 => mul_306
#   mul_299 => mul_307
#   mul_300 => mul_308
#   mul_301 => mul_309
#   mul_302 => mul_310
#   mul_303 => mul_311
#   mul_304 => mul_312
#   mul_305 => mul_313
#   mul_306 => mul_314
#   mul_307 => mul_315
#   mul_308 => mul_316
#   mul_309 => mul_317
#   mul_310 => mul_318
#   mul_311 => mul_319
#   mul_312 => mul_320
#   mul_313 => mul_321
#   mul_314 => mul_322
#   mul_315 => mul_323
#   mul_316 => mul_324
#   mul_317 => mul_325
#   mul_318 => mul_326
#   mul_319 => mul_327
#   mul_320 => mul_328
#   mul_321 => mul_329
#   mul_322 => mul_330
#   mul_323 => mul_331
#   mul_324 => mul_332
#   mul_325 => mul_333
#   mul_326 => mul_334
#   mul_327 => mul_335
#   mul_328 => mul_336
#   mul_329 => mul_337
#   mul_330 => mul_338
#   mul_331 => mul_339
#   mul_332 => mul_340
#   mul_333 => mul_341
#   mul_334 => mul_342
#   mul_339 => mul_350
#   mul_340 => mul_351
#   mul_341 => mul_352
#   mul_342 => mul_353
#   mul_343 => mul_354
#   mul_344 => mul_355
#   mul_345 => mul_356
#   mul_346 => mul_357
#   mul_347 => mul_358
#   mul_348 => mul_359
#   mul_349 => mul_360
#   mul_350 => mul_361
#   mul_351 => mul_362
#   mul_352 => mul_363
#   mul_353 => mul_364
#   mul_354 => mul_365
#   mul_355 => mul_366
#   mul_356 => mul_367
#   mul_357 => mul_368
#   mul_358 => mul_369
#   mul_359 => mul_370
#   mul_360 => mul_371
#   mul_361 => mul_372
#   mul_362 => mul_373
#   mul_363 => mul_374
#   mul_364 => mul_375
#   mul_365 => mul_376
#   mul_366 => mul_377
#   mul_367 => mul_378
#   mul_368 => mul_379
#   mul_369 => mul_380
#   mul_370 => mul_381
#   mul_371 => mul_382
#   mul_372 => mul_383
#   mul_373 => mul_384
#   mul_374 => mul_385
#   mul_375 => mul_386
#   mul_376 => mul_387
#   mul_377 => mul_388
#   mul_378 => mul_389
#   mul_379 => mul_390
#   mul_380 => mul_391
#   mul_381 => mul_392
#   mul_382 => mul_393
#   mul_383 => mul_394
#   mul_384 => mul_395
#   mul_385 => mul_396
#   mul_386 => mul_397
#   mul_387 => mul_398
#   mul_388 => mul_399
#   mul_389 => mul_400
#   mul_390 => mul_401
#   mul_391 => mul_402
#   mul_392 => mul_403
#   mul_393 => mul_404
#   mul_394 => mul_405
#   mul_395 => mul_406
#   mul_396 => mul_407
#   mul_397 => mul_408
#   mul_398 => mul_409
#   mul_399 => mul_410
#   mul_400 => mul_411
#   mul_401 => mul_412
#   mul_402 => mul_413
#   mul_403 => mul_414
#   mul_404 => mul_415
#   mul_405 => mul_416
#   mul_406 => mul_417
#   mul_407 => mul_418
#   mul_408 => mul_419
#   mul_409 => mul_420
#   mul_410 => mul_421
#   mul_411 => mul_422
#   mul_412 => mul_423
#   mul_413 => mul_424
#   mul_414 => mul_425
#   mul_415 => mul_426
#   mul_416 => mul_427
#   mul_417 => mul_428
#   mul_418 => mul_429
#   mul_419 => mul_430
#   mul_420 => mul_431
#   mul_421 => mul_432
#   mul_422 => mul_433
#   mul_423 => mul_434
#   mul_424 => mul_435
#   mul_425 => mul_436
#   mul_426 => mul_437
#   mul_427 => mul_438
#   mul_428 => mul_439
#   mul_429 => mul_440
#   mul_430 => mul_441
#   mul_431 => mul_442
#   mul_432 => mul_443
#   mul_433 => mul_444
#   mul_434 => mul_445
#   mul_435 => mul_446
#   mul_436 => mul_447
#   mul_437 => mul_448
#   mul_438 => mul_449
#   mul_439 => mul_450
#   mul_440 => mul_451
#   ones_like_10 => full_default_44
#   ones_like_11 => full_default_47
#   ones_like_12 => full_default_50
#   ones_like_7 => full_default_31
#   ones_like_8 => full_default_34
#   ones_like_9 => full_default_37
#   sub_29 => sub_29
#   sub_30 => sub_30
#   sub_31 => sub_31
#   sub_32 => sub_32
#   sub_34 => sub_34
#   sub_35 => sub_35
#   sub_41 => sub_41
#   sub_42 => sub_42
#   sub_43 => sub_43
#   sub_44 => sub_44
#   sub_46 => sub_46
#   sub_47 => sub_47
#   sy_1 => clamp_max_6
#   sy_2 => clamp_max_11
#   t_42 => add_177
#   t_43 => add_180
#   t_44 => add_183
#   t_45 => add_186
#   t_46 => add_189
#   t_47 => add_192
#   t_48 => add_195
#   t_49 => add_202
#   t_50 => add_205
#   t_51 => add_208
#   t_52 => add_211
#   t_53 => add_214
#   t_54 => add_217
#   t_55 => add_220
#   t_56 => add_227
#   t_57 => add_230
#   t_58 => add_233
#   t_59 => add_236
#   t_60 => add_239
#   t_61 => add_242
#   t_62 => add_245
#   t_63 => add_256
#   t_64 => add_259
#   t_65 => add_262
#   t_66 => add_265
#   t_67 => add_268
#   t_68 => add_271
#   t_69 => add_274
#   t_70 => add_281
#   t_71 => add_284
#   t_72 => add_287
#   t_73 => add_290
#   t_74 => add_293
#   t_75 => add_296
#   t_76 => add_299
#   t_77 => add_306
#   t_78 => add_309
#   t_79 => add_312
#   t_80 => add_315
#   t_81 => add_318
#   t_82 => add_321
#   t_83 => add_324
#   truediv_100 => div_100
#   truediv_101 => div_101
#   truediv_102 => div_102
#   truediv_103 => div_103
#   truediv_104 => div_104
#   truediv_105 => div_105
#   truediv_106 => div_106
#   truediv_107 => div_107
#   truediv_108 => div_108
#   truediv_109 => div_109
#   truediv_110 => div_110
#   truediv_111 => div_111
#   truediv_112 => div_112
#   truediv_113 => div_113
#   truediv_114 => div_114
#   truediv_115 => div_115
#   truediv_116 => div_116
#   truediv_117 => div_117
#   truediv_60 => div_60
#   truediv_61 => div_61
#   truediv_62 => div_62
#   truediv_63 => div_63
#   truediv_64 => div_64
#   truediv_65 => div_65
#   truediv_66 => div_66
#   truediv_67 => div_67
#   truediv_68 => div_68
#   truediv_69 => div_69
#   truediv_70 => div_70
#   truediv_71 => div_71
#   truediv_72 => div_72
#   truediv_73 => div_73
#   truediv_74 => div_74
#   truediv_75 => div_75
#   truediv_76 => div_76
#   truediv_77 => div_77
#   truediv_78 => div_78
#   truediv_79 => div_79
#   truediv_80 => div_80
#   truediv_81 => div_81
#   truediv_82 => div_82
#   truediv_83 => div_83
#   truediv_84 => div_84
#   truediv_85 => div_85
#   truediv_86 => div_86
#   truediv_91 => div_91
#   truediv_92 => div_92
#   truediv_93 => div_93
#   truediv_94 => div_94
#   truediv_95 => div_95
#   truediv_96 => div_96
#   truediv_97 => div_97
#   truediv_98 => div_98
#   truediv_99 => div_99
#   where_14 => full_default_32, where_23
#   where_15 => full_default_33, where_24
#   where_16 => full_default_35, where_25
#   where_17 => full_default_36, where_26
#   where_18 => full_default_38, where_27
#   where_19 => full_default_39, where_28
#   where_21 => full_default_45, where_33
#   where_22 => full_default_46, where_34
#   where_23 => full_default_48, where_35
#   where_24 => full_default_49, where_36
#   where_25 => full_default_51, where_37
#   where_26 => full_default_52, where_38
#   x_2 => add_173
#   x_3 => add_252
#   y_2 => add_174
#   y_3 => add_253
# Graph fragment:
#   %clamp_max_6 : [num_users=5] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_9, 1759), kwargs = {})
#   %index_8 : [num_users=7] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_438, [%clamp_max_6, %clamp_max_5]), kwargs = {})
#   %convert_element_type_18 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%clamp_max_5, torch.float64), kwargs = {})
#   %add_173 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_18, 0.5), kwargs = {})
#   %div_60 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_173, 1680), kwargs = {})
#   %mul_241 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_60, 2), kwargs = {})
#   %sub_29 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_241, 1), kwargs = {})
#   %mul_243 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_442, %sub_29), kwargs = {})
#   %convert_element_type_19 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%clamp_max_6, torch.float64), kwargs = {})
#   %add_174 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_19, 0.5), kwargs = {})
#   %div_61 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_174, 1760), kwargs = {})
#   %mul_242 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_61, 2), kwargs = {})
#   %sub_30 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_242), kwargs = {})
#   %mul_244 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_444, %sub_30), kwargs = {})
#   %add_175 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_243, %mul_244), kwargs = {})
#   %convert_element_type_20 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_8, torch.float64), kwargs = {})
#   %mul_245 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_446, %convert_element_type_20), kwargs = {})
#   %add_176 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_175, %mul_245), kwargs = {})
#   %full_default_31 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_246 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_448, %full_default_31), kwargs = {})
#   %add_177 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_176, %mul_246), kwargs = {})
#   %mul_255 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_466, %sub_29), kwargs = {})
#   %mul_256 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_468, %sub_30), kwargs = {})
#   %add_184 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_255, %mul_256), kwargs = {})
#   %mul_257 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_470, %convert_element_type_20), kwargs = {})
#   %add_185 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_184, %mul_257), kwargs = {})
#   %mul_258 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_472, %full_default_31), kwargs = {})
#   %add_186 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_185, %mul_258), kwargs = {})
#   %abs_24 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_186,), kwargs = {})
#   %gt_18 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_24, 1e-12), kwargs = {})
#   %full_default_32 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_23 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_18, %add_186, %full_default_32), kwargs = {})
#   %div_62 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_177, %where_23), kwargs = {})
#   %mul_259 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_474, %div_62), kwargs = {})
#   %mul_247 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_450, %sub_29), kwargs = {})
#   %mul_248 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_452, %sub_30), kwargs = {})
#   %add_178 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_247, %mul_248), kwargs = {})
#   %mul_249 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_454, %convert_element_type_20), kwargs = {})
#   %add_179 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_178, %mul_249), kwargs = {})
#   %mul_250 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_456, %full_default_31), kwargs = {})
#   %add_180 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_179, %mul_250), kwargs = {})
#   %div_63 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_180, %where_23), kwargs = {})
#   %mul_260 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_476, %div_63), kwargs = {})
#   %add_187 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_259, %mul_260), kwargs = {})
#   %mul_251 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_458, %sub_29), kwargs = {})
#   %mul_252 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_460, %sub_30), kwargs = {})
#   %add_181 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_251, %mul_252), kwargs = {})
#   %mul_253 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_462, %convert_element_type_20), kwargs = {})
#   %add_182 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_181, %mul_253), kwargs = {})
#   %mul_254 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_464, %full_default_31), kwargs = {})
#   %add_183 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_182, %mul_254), kwargs = {})
#   %div_64 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_183, %where_23), kwargs = {})
#   %mul_261 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_478, %div_64), kwargs = {})
#   %add_188 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_187, %mul_261), kwargs = {})
#   %div_65 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_186, %where_23), kwargs = {})
#   %mul_262 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_480, %div_65), kwargs = {})
#   %add_189 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_188, %mul_262), kwargs = {})
#   %mul_271 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_498, %div_62), kwargs = {})
#   %mul_272 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_500, %div_63), kwargs = {})
#   %add_196 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_271, %mul_272), kwargs = {})
#   %mul_273 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_502, %div_64), kwargs = {})
#   %add_197 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_196, %mul_273), kwargs = {})
#   %mul_274 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_504, %div_65), kwargs = {})
#   %add_198 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_197, %mul_274), kwargs = {})
#   %abs_25 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_198,), kwargs = {})
#   %gt_19 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_25, 1e-12), kwargs = {})
#   %full_default_33 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_24 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_19, %add_198, %full_default_33), kwargs = {})
#   %div_66 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_189, %where_24), kwargs = {})
#   %mul_263 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_482, %div_62), kwargs = {})
#   %mul_264 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_484, %div_63), kwargs = {})
#   %add_190 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_263, %mul_264), kwargs = {})
#   %mul_265 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_486, %div_64), kwargs = {})
#   %add_191 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_190, %mul_265), kwargs = {})
#   %mul_266 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_488, %div_65), kwargs = {})
#   %add_192 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_191, %mul_266), kwargs = {})
#   %div_67 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_192, %where_24), kwargs = {})
#   %mul_267 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_490, %div_62), kwargs = {})
#   %mul_268 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_492, %div_63), kwargs = {})
#   %add_193 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_267, %mul_268), kwargs = {})
#   %mul_269 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_494, %div_64), kwargs = {})
#   %add_194 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_193, %mul_269), kwargs = {})
#   %mul_270 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_496, %div_65), kwargs = {})
#   %add_195 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_194, %mul_270), kwargs = {})
#   %div_68 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_195, %where_24), kwargs = {})
#   %add_199 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_173, 1), kwargs = {})
#   %div_69 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_199, 1680), kwargs = {})
#   %mul_275 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_69, 2), kwargs = {})
#   %sub_31 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_275, 1), kwargs = {})
#   %mul_277 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_506, %sub_31), kwargs = {})
#   %div_70 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_174, 1760), kwargs = {})
#   %mul_276 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_70, 2), kwargs = {})
#   %sub_32 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_276), kwargs = {})
#   %mul_278 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_508, %sub_32), kwargs = {})
#   %add_200 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_277, %mul_278), kwargs = {})
#   %convert_element_type_21 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_8, torch.float64), kwargs = {})
#   %mul_279 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_510, %convert_element_type_21), kwargs = {})
#   %add_201 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_200, %mul_279), kwargs = {})
#   %full_default_34 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_280 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_512, %full_default_34), kwargs = {})
#   %add_202 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_201, %mul_280), kwargs = {})
#   %mul_289 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_530, %sub_31), kwargs = {})
#   %mul_290 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_532, %sub_32), kwargs = {})
#   %add_209 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_289, %mul_290), kwargs = {})
#   %mul_291 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_534, %convert_element_type_21), kwargs = {})
#   %add_210 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_209, %mul_291), kwargs = {})
#   %mul_292 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_536, %full_default_34), kwargs = {})
#   %add_211 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_210, %mul_292), kwargs = {})
#   %abs_26 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_211,), kwargs = {})
#   %gt_20 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_26, 1e-12), kwargs = {})
#   %full_default_35 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_25 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_20, %add_211, %full_default_35), kwargs = {})
#   %div_71 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_202, %where_25), kwargs = {})
#   %mul_293 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_538, %div_71), kwargs = {})
#   %mul_281 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_514, %sub_31), kwargs = {})
#   %mul_282 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_516, %sub_32), kwargs = {})
#   %add_203 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_281, %mul_282), kwargs = {})
#   %mul_283 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_518, %convert_element_type_21), kwargs = {})
#   %add_204 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_203, %mul_283), kwargs = {})
#   %mul_284 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_520, %full_default_34), kwargs = {})
#   %add_205 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_204, %mul_284), kwargs = {})
#   %div_72 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_205, %where_25), kwargs = {})
#   %mul_294 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_540, %div_72), kwargs = {})
#   %add_212 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_293, %mul_294), kwargs = {})
#   %mul_285 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_522, %sub_31), kwargs = {})
#   %mul_286 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_524, %sub_32), kwargs = {})
#   %add_206 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_285, %mul_286), kwargs = {})
#   %mul_287 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_526, %convert_element_type_21), kwargs = {})
#   %add_207 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_206, %mul_287), kwargs = {})
#   %mul_288 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_528, %full_default_34), kwargs = {})
#   %add_208 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_207, %mul_288), kwargs = {})
#   %div_73 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_208, %where_25), kwargs = {})
#   %mul_295 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_542, %div_73), kwargs = {})
#   %add_213 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_212, %mul_295), kwargs = {})
#   %div_74 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_211, %where_25), kwargs = {})
#   %mul_296 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_544, %div_74), kwargs = {})
#   %add_214 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_213, %mul_296), kwargs = {})
#   %mul_305 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_562, %div_71), kwargs = {})
#   %mul_306 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_564, %div_72), kwargs = {})
#   %add_221 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_305, %mul_306), kwargs = {})
#   %mul_307 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_566, %div_73), kwargs = {})
#   %add_222 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_221, %mul_307), kwargs = {})
#   %mul_308 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_568, %div_74), kwargs = {})
#   %add_223 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_222, %mul_308), kwargs = {})
#   %abs_27 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_223,), kwargs = {})
#   %gt_21 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_27, 1e-12), kwargs = {})
#   %full_default_36 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_26 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_21, %add_223, %full_default_36), kwargs = {})
#   %div_75 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_214, %where_26), kwargs = {})
#   %mul_297 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_546, %div_71), kwargs = {})
#   %mul_298 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_548, %div_72), kwargs = {})
#   %add_215 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_297, %mul_298), kwargs = {})
#   %mul_299 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_550, %div_73), kwargs = {})
#   %add_216 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_215, %mul_299), kwargs = {})
#   %mul_300 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_552, %div_74), kwargs = {})
#   %add_217 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_216, %mul_300), kwargs = {})
#   %div_76 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_217, %where_26), kwargs = {})
#   %mul_301 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_554, %div_71), kwargs = {})
#   %mul_302 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_556, %div_72), kwargs = {})
#   %add_218 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_301, %mul_302), kwargs = {})
#   %mul_303 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_558, %div_73), kwargs = {})
#   %add_219 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_218, %mul_303), kwargs = {})
#   %mul_304 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_560, %div_74), kwargs = {})
#   %add_220 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_219, %mul_304), kwargs = {})
#   %div_77 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_220, %where_26), kwargs = {})
#   %div_78 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_173, 1680), kwargs = {})
#   %mul_309 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_78, 2), kwargs = {})
#   %sub_34 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_309, 1), kwargs = {})
#   %mul_311 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_570, %sub_34), kwargs = {})
#   %add_224 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_174, 1), kwargs = {})
#   %div_79 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_224, 1760), kwargs = {})
#   %mul_310 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_79, 2), kwargs = {})
#   %sub_35 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_310), kwargs = {})
#   %mul_312 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_572, %sub_35), kwargs = {})
#   %add_225 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_311, %mul_312), kwargs = {})
#   %convert_element_type_22 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_8, torch.float64), kwargs = {})
#   %mul_313 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_574, %convert_element_type_22), kwargs = {})
#   %add_226 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_225, %mul_313), kwargs = {})
#   %full_default_37 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_314 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_576, %full_default_37), kwargs = {})
#   %add_227 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_226, %mul_314), kwargs = {})
#   %mul_323 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_594, %sub_34), kwargs = {})
#   %mul_324 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_596, %sub_35), kwargs = {})
#   %add_234 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_323, %mul_324), kwargs = {})
#   %mul_325 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_598, %convert_element_type_22), kwargs = {})
#   %add_235 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_234, %mul_325), kwargs = {})
#   %mul_326 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_600, %full_default_37), kwargs = {})
#   %add_236 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_235, %mul_326), kwargs = {})
#   %abs_28 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_236,), kwargs = {})
#   %gt_22 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_28, 1e-12), kwargs = {})
#   %full_default_38 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_27 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_22, %add_236, %full_default_38), kwargs = {})
#   %div_80 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_227, %where_27), kwargs = {})
#   %mul_327 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_602, %div_80), kwargs = {})
#   %mul_315 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_578, %sub_34), kwargs = {})
#   %mul_316 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_580, %sub_35), kwargs = {})
#   %add_228 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_315, %mul_316), kwargs = {})
#   %mul_317 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_582, %convert_element_type_22), kwargs = {})
#   %add_229 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_228, %mul_317), kwargs = {})
#   %mul_318 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_584, %full_default_37), kwargs = {})
#   %add_230 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_229, %mul_318), kwargs = {})
#   %div_81 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_230, %where_27), kwargs = {})
#   %mul_328 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_604, %div_81), kwargs = {})
#   %add_237 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_327, %mul_328), kwargs = {})
#   %mul_319 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_586, %sub_34), kwargs = {})
#   %mul_320 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_588, %sub_35), kwargs = {})
#   %add_231 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_319, %mul_320), kwargs = {})
#   %mul_321 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_590, %convert_element_type_22), kwargs = {})
#   %add_232 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_231, %mul_321), kwargs = {})
#   %mul_322 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_592, %full_default_37), kwargs = {})
#   %add_233 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_232, %mul_322), kwargs = {})
#   %div_82 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_233, %where_27), kwargs = {})
#   %mul_329 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_606, %div_82), kwargs = {})
#   %add_238 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_237, %mul_329), kwargs = {})
#   %div_83 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_236, %where_27), kwargs = {})
#   %mul_330 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_608, %div_83), kwargs = {})
#   %add_239 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_238, %mul_330), kwargs = {})
#   %mul_339 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_626, %div_80), kwargs = {})
#   %mul_340 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_628, %div_81), kwargs = {})
#   %add_246 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_339, %mul_340), kwargs = {})
#   %mul_341 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_630, %div_82), kwargs = {})
#   %add_247 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_246, %mul_341), kwargs = {})
#   %mul_342 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_632, %div_83), kwargs = {})
#   %add_248 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_247, %mul_342), kwargs = {})
#   %abs_29 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_248,), kwargs = {})
#   %gt_23 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_29, 1e-12), kwargs = {})
#   %full_default_39 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_28 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_23, %add_248, %full_default_39), kwargs = {})
#   %div_84 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_239, %where_28), kwargs = {})
#   %mul_331 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_610, %div_80), kwargs = {})
#   %mul_332 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_612, %div_81), kwargs = {})
#   %add_240 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_331, %mul_332), kwargs = {})
#   %mul_333 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_614, %div_82), kwargs = {})
#   %add_241 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_240, %mul_333), kwargs = {})
#   %mul_334 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_616, %div_83), kwargs = {})
#   %add_242 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_241, %mul_334), kwargs = {})
#   %div_85 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_242, %where_28), kwargs = {})
#   %mul_335 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_618, %div_80), kwargs = {})
#   %mul_336 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_620, %div_81), kwargs = {})
#   %add_243 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_335, %mul_336), kwargs = {})
#   %mul_337 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_622, %div_82), kwargs = {})
#   %add_244 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_243, %mul_337), kwargs = {})
#   %mul_338 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_624, %div_83), kwargs = {})
#   %add_245 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_244, %mul_338), kwargs = {})
#   %div_86 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_245, %where_28), kwargs = {})
#   %clamp_max_11 : [num_users=5] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_15, 1759), kwargs = {})
#   %index_14 : [num_users=7] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_641, [%clamp_max_11, %clamp_max_10]), kwargs = {})
#   %convert_element_type_26 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%clamp_max_10, torch.float64), kwargs = {})
#   %add_252 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_26, 0.5), kwargs = {})
#   %div_91 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_252, 1680), kwargs = {})
#   %mul_350 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_91, 2), kwargs = {})
#   %sub_41 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_350, 1), kwargs = {})
#   %mul_352 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_645, %sub_41), kwargs = {})
#   %convert_element_type_27 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%clamp_max_11, torch.float64), kwargs = {})
#   %add_253 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_27, 0.5), kwargs = {})
#   %div_92 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_253, 1760), kwargs = {})
#   %mul_351 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_92, 2), kwargs = {})
#   %sub_42 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_351), kwargs = {})
#   %mul_353 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_647, %sub_42), kwargs = {})
#   %add_254 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_352, %mul_353), kwargs = {})
#   %convert_element_type_28 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_14, torch.float64), kwargs = {})
#   %mul_354 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_649, %convert_element_type_28), kwargs = {})
#   %add_255 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_254, %mul_354), kwargs = {})
#   %full_default_44 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_355 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_651, %full_default_44), kwargs = {})
#   %add_256 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_255, %mul_355), kwargs = {})
#   %mul_364 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_669, %sub_41), kwargs = {})
#   %mul_365 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_671, %sub_42), kwargs = {})
#   %add_263 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_364, %mul_365), kwargs = {})
#   %mul_366 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_673, %convert_element_type_28), kwargs = {})
#   %add_264 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_263, %mul_366), kwargs = {})
#   %mul_367 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_675, %full_default_44), kwargs = {})
#   %add_265 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_264, %mul_367), kwargs = {})
#   %abs_34 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_265,), kwargs = {})
#   %gt_27 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_34, 1e-12), kwargs = {})
#   %full_default_45 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_33 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_27, %add_265, %full_default_45), kwargs = {})
#   %div_93 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_256, %where_33), kwargs = {})
#   %mul_368 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_677, %div_93), kwargs = {})
#   %mul_356 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_653, %sub_41), kwargs = {})
#   %mul_357 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_655, %sub_42), kwargs = {})
#   %add_257 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_356, %mul_357), kwargs = {})
#   %mul_358 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_657, %convert_element_type_28), kwargs = {})
#   %add_258 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_257, %mul_358), kwargs = {})
#   %mul_359 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_659, %full_default_44), kwargs = {})
#   %add_259 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_258, %mul_359), kwargs = {})
#   %div_94 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_259, %where_33), kwargs = {})
#   %mul_369 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_679, %div_94), kwargs = {})
#   %add_266 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_368, %mul_369), kwargs = {})
#   %mul_360 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_661, %sub_41), kwargs = {})
#   %mul_361 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_663, %sub_42), kwargs = {})
#   %add_260 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_360, %mul_361), kwargs = {})
#   %mul_362 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_665, %convert_element_type_28), kwargs = {})
#   %add_261 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_260, %mul_362), kwargs = {})
#   %mul_363 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_667, %full_default_44), kwargs = {})
#   %add_262 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_261, %mul_363), kwargs = {})
#   %div_95 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_262, %where_33), kwargs = {})
#   %mul_370 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_681, %div_95), kwargs = {})
#   %add_267 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_266, %mul_370), kwargs = {})
#   %div_96 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_265, %where_33), kwargs = {})
#   %mul_371 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_683, %div_96), kwargs = {})
#   %add_268 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_267, %mul_371), kwargs = {})
#   %mul_380 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_701, %div_93), kwargs = {})
#   %mul_381 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_703, %div_94), kwargs = {})
#   %add_275 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_380, %mul_381), kwargs = {})
#   %mul_382 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_705, %div_95), kwargs = {})
#   %add_276 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_275, %mul_382), kwargs = {})
#   %mul_383 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_707, %div_96), kwargs = {})
#   %add_277 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_276, %mul_383), kwargs = {})
#   %abs_35 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_277,), kwargs = {})
#   %gt_28 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_35, 1e-12), kwargs = {})
#   %full_default_46 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_34 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_28, %add_277, %full_default_46), kwargs = {})
#   %div_97 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_268, %where_34), kwargs = {})
#   %mul_372 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_685, %div_93), kwargs = {})
#   %mul_373 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_687, %div_94), kwargs = {})
#   %add_269 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_372, %mul_373), kwargs = {})
#   %mul_374 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_689, %div_95), kwargs = {})
#   %add_270 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_269, %mul_374), kwargs = {})
#   %mul_375 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_691, %div_96), kwargs = {})
#   %add_271 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_270, %mul_375), kwargs = {})
#   %div_98 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_271, %where_34), kwargs = {})
#   %mul_376 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_693, %div_93), kwargs = {})
#   %mul_377 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_695, %div_94), kwargs = {})
#   %add_272 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_376, %mul_377), kwargs = {})
#   %mul_378 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_697, %div_95), kwargs = {})
#   %add_273 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_272, %mul_378), kwargs = {})
#   %mul_379 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_699, %div_96), kwargs = {})
#   %add_274 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_273, %mul_379), kwargs = {})
#   %div_99 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_274, %where_34), kwargs = {})
#   %add_278 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_252, 1), kwargs = {})
#   %div_100 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_278, 1680), kwargs = {})
#   %mul_384 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_100, 2), kwargs = {})
#   %sub_43 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_384, 1), kwargs = {})
#   %mul_386 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_709, %sub_43), kwargs = {})
#   %div_101 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_253, 1760), kwargs = {})
#   %mul_385 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_101, 2), kwargs = {})
#   %sub_44 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_385), kwargs = {})
#   %mul_387 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_711, %sub_44), kwargs = {})
#   %add_279 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_386, %mul_387), kwargs = {})
#   %convert_element_type_29 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_14, torch.float64), kwargs = {})
#   %mul_388 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_713, %convert_element_type_29), kwargs = {})
#   %add_280 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_279, %mul_388), kwargs = {})
#   %full_default_47 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_389 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_715, %full_default_47), kwargs = {})
#   %add_281 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_280, %mul_389), kwargs = {})
#   %mul_398 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_733, %sub_43), kwargs = {})
#   %mul_399 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_735, %sub_44), kwargs = {})
#   %add_288 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_398, %mul_399), kwargs = {})
#   %mul_400 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_737, %convert_element_type_29), kwargs = {})
#   %add_289 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_288, %mul_400), kwargs = {})
#   %mul_401 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_739, %full_default_47), kwargs = {})
#   %add_290 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_289, %mul_401), kwargs = {})
#   %abs_36 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_290,), kwargs = {})
#   %gt_29 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_36, 1e-12), kwargs = {})
#   %full_default_48 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_35 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_29, %add_290, %full_default_48), kwargs = {})
#   %div_102 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_281, %where_35), kwargs = {})
#   %mul_402 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_741, %div_102), kwargs = {})
#   %mul_390 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_717, %sub_43), kwargs = {})
#   %mul_391 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_719, %sub_44), kwargs = {})
#   %add_282 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_390, %mul_391), kwargs = {})
#   %mul_392 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_721, %convert_element_type_29), kwargs = {})
#   %add_283 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_282, %mul_392), kwargs = {})
#   %mul_393 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_723, %full_default_47), kwargs = {})
#   %add_284 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_283, %mul_393), kwargs = {})
#   %div_103 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_284, %where_35), kwargs = {})
#   %mul_403 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_743, %div_103), kwargs = {})
#   %add_291 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_402, %mul_403), kwargs = {})
#   %mul_394 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_725, %sub_43), kwargs = {})
#   %mul_395 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_727, %sub_44), kwargs = {})
#   %add_285 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_394, %mul_395), kwargs = {})
#   %mul_396 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_729, %convert_element_type_29), kwargs = {})
#   %add_286 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_285, %mul_396), kwargs = {})
#   %mul_397 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_731, %full_default_47), kwargs = {})
#   %add_287 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_286, %mul_397), kwargs = {})
#   %div_104 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_287, %where_35), kwargs = {})
#   %mul_404 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_745, %div_104), kwargs = {})
#   %add_292 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_291, %mul_404), kwargs = {})
#   %div_105 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_290, %where_35), kwargs = {})
#   %mul_405 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_747, %div_105), kwargs = {})
#   %add_293 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_292, %mul_405), kwargs = {})
#   %mul_414 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_765, %div_102), kwargs = {})
#   %mul_415 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_767, %div_103), kwargs = {})
#   %add_300 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_414, %mul_415), kwargs = {})
#   %mul_416 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_769, %div_104), kwargs = {})
#   %add_301 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_300, %mul_416), kwargs = {})
#   %mul_417 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_771, %div_105), kwargs = {})
#   %add_302 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_301, %mul_417), kwargs = {})
#   %abs_37 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_302,), kwargs = {})
#   %gt_30 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_37, 1e-12), kwargs = {})
#   %full_default_49 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_36 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_30, %add_302, %full_default_49), kwargs = {})
#   %div_106 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_293, %where_36), kwargs = {})
#   %mul_406 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_749, %div_102), kwargs = {})
#   %mul_407 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_751, %div_103), kwargs = {})
#   %add_294 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_406, %mul_407), kwargs = {})
#   %mul_408 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_753, %div_104), kwargs = {})
#   %add_295 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_294, %mul_408), kwargs = {})
#   %mul_409 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_755, %div_105), kwargs = {})
#   %add_296 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_295, %mul_409), kwargs = {})
#   %div_107 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_296, %where_36), kwargs = {})
#   %mul_410 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_757, %div_102), kwargs = {})
#   %mul_411 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_759, %div_103), kwargs = {})
#   %add_297 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_410, %mul_411), kwargs = {})
#   %mul_412 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_761, %div_104), kwargs = {})
#   %add_298 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_297, %mul_412), kwargs = {})
#   %mul_413 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_763, %div_105), kwargs = {})
#   %add_299 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_298, %mul_413), kwargs = {})
#   %div_108 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_299, %where_36), kwargs = {})
#   %div_109 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_252, 1680), kwargs = {})
#   %mul_418 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_109, 2), kwargs = {})
#   %sub_46 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_418, 1), kwargs = {})
#   %mul_420 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_773, %sub_46), kwargs = {})
#   %add_303 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_253, 1), kwargs = {})
#   %div_110 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_303, 1760), kwargs = {})
#   %mul_419 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_110, 2), kwargs = {})
#   %sub_47 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_419), kwargs = {})
#   %mul_421 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_775, %sub_47), kwargs = {})
#   %add_304 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_420, %mul_421), kwargs = {})
#   %convert_element_type_30 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_14, torch.float64), kwargs = {})
#   %mul_422 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_777, %convert_element_type_30), kwargs = {})
#   %add_305 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_304, %mul_422), kwargs = {})
#   %full_default_50 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_423 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_779, %full_default_50), kwargs = {})
#   %add_306 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_305, %mul_423), kwargs = {})
#   %mul_432 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_797, %sub_46), kwargs = {})
#   %mul_433 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_799, %sub_47), kwargs = {})
#   %add_313 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_432, %mul_433), kwargs = {})
#   %mul_434 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_801, %convert_element_type_30), kwargs = {})
#   %add_314 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_313, %mul_434), kwargs = {})
#   %mul_435 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_803, %full_default_50), kwargs = {})
#   %add_315 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_314, %mul_435), kwargs = {})
#   %abs_38 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_315,), kwargs = {})
#   %gt_31 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_38, 1e-12), kwargs = {})
#   %full_default_51 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_37 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_31, %add_315, %full_default_51), kwargs = {})
#   %div_111 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_306, %where_37), kwargs = {})
#   %mul_436 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_805, %div_111), kwargs = {})
#   %mul_424 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_781, %sub_46), kwargs = {})
#   %mul_425 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_783, %sub_47), kwargs = {})
#   %add_307 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_424, %mul_425), kwargs = {})
#   %mul_426 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_785, %convert_element_type_30), kwargs = {})
#   %add_308 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_307, %mul_426), kwargs = {})
#   %mul_427 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_787, %full_default_50), kwargs = {})
#   %add_309 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_308, %mul_427), kwargs = {})
#   %div_112 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_309, %where_37), kwargs = {})
#   %mul_437 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_807, %div_112), kwargs = {})
#   %add_316 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_436, %mul_437), kwargs = {})
#   %mul_428 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_789, %sub_46), kwargs = {})
#   %mul_429 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_791, %sub_47), kwargs = {})
#   %add_310 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_428, %mul_429), kwargs = {})
#   %mul_430 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_793, %convert_element_type_30), kwargs = {})
#   %add_311 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_310, %mul_430), kwargs = {})
#   %mul_431 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_795, %full_default_50), kwargs = {})
#   %add_312 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_311, %mul_431), kwargs = {})
#   %div_113 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_312, %where_37), kwargs = {})
#   %mul_438 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_809, %div_113), kwargs = {})
#   %add_317 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_316, %mul_438), kwargs = {})
#   %div_114 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_315, %where_37), kwargs = {})
#   %mul_439 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_811, %div_114), kwargs = {})
#   %add_318 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_317, %mul_439), kwargs = {})
#   %mul_448 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_829, %div_111), kwargs = {})
#   %mul_449 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_831, %div_112), kwargs = {})
#   %add_325 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_448, %mul_449), kwargs = {})
#   %mul_450 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_833, %div_113), kwargs = {})
#   %add_326 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_325, %mul_450), kwargs = {})
#   %mul_451 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_835, %div_114), kwargs = {})
#   %add_327 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_326, %mul_451), kwargs = {})
#   %abs_39 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_327,), kwargs = {})
#   %gt_32 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_39, 1e-12), kwargs = {})
#   %full_default_52 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_38 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_32, %add_327, %full_default_52), kwargs = {})
#   %div_115 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_318, %where_38), kwargs = {})
#   %mul_440 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_813, %div_111), kwargs = {})
#   %mul_441 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_815, %div_112), kwargs = {})
#   %add_319 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_440, %mul_441), kwargs = {})
#   %mul_442 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_817, %div_113), kwargs = {})
#   %add_320 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_319, %mul_442), kwargs = {})
#   %mul_443 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_819, %div_114), kwargs = {})
#   %add_321 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_320, %mul_443), kwargs = {})
#   %div_116 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_321, %where_38), kwargs = {})
#   %mul_444 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_821, %div_111), kwargs = {})
#   %mul_445 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_823, %div_112), kwargs = {})
#   %add_322 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_444, %mul_445), kwargs = {})
#   %mul_446 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_825, %div_113), kwargs = {})
#   %add_323 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_322, %mul_446), kwargs = {})
#   %mul_447 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_827, %div_114), kwargs = {})
#   %add_324 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_323, %mul_447), kwargs = {})
#   %div_117 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_324, %where_38), kwargs = {})
triton_poi_fused__to_copy_abs_add_clamp_div_gt_index_mul_ones_like_rsub_scalar_tensor_sub_where_6 = async_compile.triton('triton_poi_fused__to_copy_abs_add_clamp_div_gt_index_mul_ones_like_rsub_scalar_tensor_sub_where_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp64', 'in_ptr1': '*i64', 'in_ptr2': '*i64', 'in_ptr3': '*fp32', 'in_ptr4': '*i64', 'in_ptr5': '*i64', 'in_ptr6': '*fp64', 'out_ptr25': '*fp64', 'out_ptr26': '*fp64', 'out_ptr27': '*fp64', 'out_ptr29': '*fp64', 'out_ptr30': '*fp64', 'out_ptr31': '*fp64', 'out_ptr33': '*fp64', 'out_ptr34': '*fp64', 'out_ptr35': '*fp64', 'out_ptr37': '*fp64', 'out_ptr38': '*fp64', 'out_ptr39': '*fp64', 'out_ptr41': '*fp64', 'out_ptr42': '*fp64', 'out_ptr43': '*fp64', 'out_ptr45': '*fp64', 'out_ptr46': '*fp64', 'out_ptr47': '*fp64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=84, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]], (18,): [['tt.divisibility', 16]], (19,): [['tt.divisibility', 16]], (20,): [['tt.divisibility', 16]], (21,): [['tt.divisibility', 16]], (22,): [['tt.divisibility', 16]], (23,): [['tt.divisibility', 16]], (24,): [['tt.divisibility', 16]], (25,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_abs_add_clamp_div_gt_index_mul_ones_like_rsub_scalar_tensor_sub_where_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 36, 'num_reduction': 0, 'backend_hash': '29F2B9B886C58616D2BB0E915E350E62F3834460A30F937A653E082AAE8DE289', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_abs_add_clamp_div_gt_index_mul_ones_like_rsub_scalar_tensor_sub_where_6(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr25, out_ptr26, out_ptr27, out_ptr29, out_ptr30, out_ptr31, out_ptr33, out_ptr34, out_ptr35, out_ptr37, out_ptr38, out_ptr39, out_ptr41, out_ptr42, out_ptr43, out_ptr45, out_ptr46, out_ptr47, xnumel, XBLOCK : tl.constexpr):
    xnumel = 184800
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (16))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = tl.load(in_ptr1 + (x0), xmask)
    tmp13 = tl.load(in_ptr0 + (17))
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK])
    tmp15 = tl.load(in_ptr2 + (x0), xmask)
    tmp26 = tl.load(in_ptr0 + (18))
    tmp27 = tl.broadcast_to(tmp26, [XBLOCK])
    tmp42 = tl.load(in_ptr0 + (19))
    tmp43 = tl.broadcast_to(tmp42, [XBLOCK])
    tmp62 = tl.load(in_ptr0 + (28))
    tmp63 = tl.broadcast_to(tmp62, [XBLOCK])
    tmp65 = tl.load(in_ptr0 + (29))
    tmp66 = tl.broadcast_to(tmp65, [XBLOCK])
    tmp69 = tl.load(in_ptr0 + (30))
    tmp70 = tl.broadcast_to(tmp69, [XBLOCK])
    tmp73 = tl.load(in_ptr0 + (31))
    tmp74 = tl.broadcast_to(tmp73, [XBLOCK])
    tmp85 = tl.load(in_ptr0 + (20))
    tmp86 = tl.broadcast_to(tmp85, [XBLOCK])
    tmp88 = tl.load(in_ptr0 + (21))
    tmp89 = tl.broadcast_to(tmp88, [XBLOCK])
    tmp92 = tl.load(in_ptr0 + (22))
    tmp93 = tl.broadcast_to(tmp92, [XBLOCK])
    tmp96 = tl.load(in_ptr0 + (23))
    tmp97 = tl.broadcast_to(tmp96, [XBLOCK])
    tmp108 = tl.load(in_ptr0 + (24))
    tmp109 = tl.broadcast_to(tmp108, [XBLOCK])
    tmp111 = tl.load(in_ptr0 + (25))
    tmp112 = tl.broadcast_to(tmp111, [XBLOCK])
    tmp115 = tl.load(in_ptr0 + (26))
    tmp116 = tl.broadcast_to(tmp115, [XBLOCK])
    tmp119 = tl.load(in_ptr0 + (27))
    tmp120 = tl.broadcast_to(tmp119, [XBLOCK])
    tmp131 = tl.load(in_ptr4 + (x0), xmask)
    tmp138 = tl.load(in_ptr5 + (x0), xmask)
    tmp218 = tl.load(in_ptr6 + (28))
    tmp219 = tl.broadcast_to(tmp218, [XBLOCK])
    tmp226 = tl.load(in_ptr6 + (29))
    tmp227 = tl.broadcast_to(tmp226, [XBLOCK])
    tmp231 = tl.load(in_ptr6 + (30))
    tmp232 = tl.broadcast_to(tmp231, [XBLOCK])
    tmp236 = tl.load(in_ptr6 + (31))
    tmp237 = tl.broadcast_to(tmp236, [XBLOCK])
    tmp241 = tl.load(in_ptr6 + (16))
    tmp242 = tl.broadcast_to(tmp241, [XBLOCK])
    tmp244 = tl.load(in_ptr6 + (17))
    tmp245 = tl.broadcast_to(tmp244, [XBLOCK])
    tmp248 = tl.load(in_ptr6 + (18))
    tmp249 = tl.broadcast_to(tmp248, [XBLOCK])
    tmp252 = tl.load(in_ptr6 + (19))
    tmp253 = tl.broadcast_to(tmp252, [XBLOCK])
    tmp260 = tl.load(in_ptr6 + (20))
    tmp261 = tl.broadcast_to(tmp260, [XBLOCK])
    tmp263 = tl.load(in_ptr6 + (21))
    tmp264 = tl.broadcast_to(tmp263, [XBLOCK])
    tmp267 = tl.load(in_ptr6 + (22))
    tmp268 = tl.broadcast_to(tmp267, [XBLOCK])
    tmp271 = tl.load(in_ptr6 + (23))
    tmp272 = tl.broadcast_to(tmp271, [XBLOCK])
    tmp276 = tl.load(in_ptr6 + (24))
    tmp277 = tl.broadcast_to(tmp276, [XBLOCK])
    tmp279 = tl.load(in_ptr6 + (25))
    tmp280 = tl.broadcast_to(tmp279, [XBLOCK])
    tmp283 = tl.load(in_ptr6 + (26))
    tmp284 = tl.broadcast_to(tmp283, [XBLOCK])
    tmp287 = tl.load(in_ptr6 + (27))
    tmp288 = tl.broadcast_to(tmp287, [XBLOCK])
    tmp3 = tmp2.to(tl.float64)
    tmp4 = tl.full([1], 0.5, tl.float64)
    tmp5 = tmp3 + tmp4
    tmp6 = tl.full([1], 0.0005952380952380953, tl.float64)
    tmp7 = tmp5 * tmp6
    tmp8 = tl.full([1], 2.0, tl.float64)
    tmp9 = tmp7 * tmp8
    tmp10 = tl.full([1], 1.0, tl.float64)
    tmp11 = tmp9 - tmp10
    tmp12 = tmp1 * tmp11
    tmp16 = tl.full([1], 1759, tl.int64)
    tmp17 = triton_helpers.minimum(tmp15, tmp16)
    tmp18 = tmp17.to(tl.float64)
    tmp19 = tmp18 + tmp4
    tmp20 = tl.full([1], 0.0005681818181818182, tl.float64)
    tmp21 = tmp19 * tmp20
    tmp22 = tmp21 * tmp8
    tmp23 = tmp10 - tmp22
    tmp24 = tmp14 * tmp23
    tmp25 = tmp12 + tmp24
    tmp28 = tl.full([XBLOCK], 1760, tl.int32)
    tmp29 = tmp17 + tmp28
    tmp30 = tmp17 < 0
    tmp31 = tl.where(tmp30, tmp29, tmp17)
    tl.device_assert(((0 <= tmp31) & (tmp31 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp31 < 1760")
    tmp33 = tl.full([XBLOCK], 1680, tl.int32)
    tmp34 = tmp2 + tmp33
    tmp35 = tmp2 < 0
    tmp36 = tl.where(tmp35, tmp34, tmp2)
    tl.device_assert(((0 <= tmp36) & (tmp36 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp36 < 1680")
    tmp38 = tl.load(in_ptr3 + (59136000 + tmp36 + 1680*tmp31), xmask, eviction_policy='evict_last')
    tmp39 = tmp38.to(tl.float64)
    tmp40 = tmp27 * tmp39
    tmp41 = tmp25 + tmp40
    tmp44 = tmp43 * tmp10
    tmp45 = tmp41 + tmp44
    tmp46 = tmp5 + tmp10
    tmp47 = tmp46 * tmp6
    tmp48 = tmp47 * tmp8
    tmp49 = tmp48 - tmp10
    tmp50 = tmp1 * tmp49
    tmp51 = tmp50 + tmp24
    tmp52 = tmp51 + tmp40
    tmp53 = tmp52 + tmp44
    tmp54 = tmp19 + tmp10
    tmp55 = tmp54 * tmp20
    tmp56 = tmp55 * tmp8
    tmp57 = tmp10 - tmp56
    tmp58 = tmp14 * tmp57
    tmp59 = tmp12 + tmp58
    tmp60 = tmp59 + tmp40
    tmp61 = tmp60 + tmp44
    tmp64 = tmp63 * tmp11
    tmp67 = tmp66 * tmp23
    tmp68 = tmp64 + tmp67
    tmp71 = tmp70 * tmp39
    tmp72 = tmp68 + tmp71
    tmp75 = tmp74 * tmp10
    tmp76 = tmp72 + tmp75
    tmp77 = tmp63 * tmp49
    tmp78 = tmp77 + tmp67
    tmp79 = tmp78 + tmp71
    tmp80 = tmp79 + tmp75
    tmp81 = tmp66 * tmp57
    tmp82 = tmp64 + tmp81
    tmp83 = tmp82 + tmp71
    tmp84 = tmp83 + tmp75
    tmp87 = tmp86 * tmp11
    tmp90 = tmp89 * tmp23
    tmp91 = tmp87 + tmp90
    tmp94 = tmp93 * tmp39
    tmp95 = tmp91 + tmp94
    tmp98 = tmp97 * tmp10
    tmp99 = tmp95 + tmp98
    tmp100 = tmp86 * tmp49
    tmp101 = tmp100 + tmp90
    tmp102 = tmp101 + tmp94
    tmp103 = tmp102 + tmp98
    tmp104 = tmp89 * tmp57
    tmp105 = tmp87 + tmp104
    tmp106 = tmp105 + tmp94
    tmp107 = tmp106 + tmp98
    tmp110 = tmp109 * tmp11
    tmp113 = tmp112 * tmp23
    tmp114 = tmp110 + tmp113
    tmp117 = tmp116 * tmp39
    tmp118 = tmp114 + tmp117
    tmp121 = tmp120 * tmp10
    tmp122 = tmp118 + tmp121
    tmp123 = tmp109 * tmp49
    tmp124 = tmp123 + tmp113
    tmp125 = tmp124 + tmp117
    tmp126 = tmp125 + tmp121
    tmp127 = tmp112 * tmp57
    tmp128 = tmp110 + tmp127
    tmp129 = tmp128 + tmp117
    tmp130 = tmp129 + tmp121
    tmp132 = tmp131.to(tl.float64)
    tmp133 = tmp132 + tmp4
    tmp134 = tmp133 * tmp6
    tmp135 = tmp134 * tmp8
    tmp136 = tmp135 - tmp10
    tmp137 = tmp1 * tmp136
    tmp139 = triton_helpers.minimum(tmp138, tmp16)
    tmp140 = tmp139.to(tl.float64)
    tmp141 = tmp140 + tmp4
    tmp142 = tmp141 * tmp20
    tmp143 = tmp142 * tmp8
    tmp144 = tmp10 - tmp143
    tmp145 = tmp14 * tmp144
    tmp146 = tmp137 + tmp145
    tmp147 = tmp139 + tmp28
    tmp148 = tmp139 < 0
    tmp149 = tl.where(tmp148, tmp147, tmp139)
    tl.device_assert(((0 <= tmp149) & (tmp149 < 1760)) | ~(xmask), "index out of bounds: 0 <= tmp149 < 1760")
    tmp151 = tmp131 + tmp33
    tmp152 = tmp131 < 0
    tmp153 = tl.where(tmp152, tmp151, tmp131)
    tl.device_assert(((0 <= tmp153) & (tmp153 < 1680)) | ~(xmask), "index out of bounds: 0 <= tmp153 < 1680")
    tmp155 = tl.load(in_ptr3 + (59136000 + tmp153 + 1680*tmp149), xmask, eviction_policy='evict_last')
    tmp156 = tmp155.to(tl.float64)
    tmp157 = tmp27 * tmp156
    tmp158 = tmp146 + tmp157
    tmp159 = tmp158 + tmp44
    tmp160 = tmp133 + tmp10
    tmp161 = tmp160 * tmp6
    tmp162 = tmp161 * tmp8
    tmp163 = tmp162 - tmp10
    tmp164 = tmp1 * tmp163
    tmp165 = tmp164 + tmp145
    tmp166 = tmp165 + tmp157
    tmp167 = tmp166 + tmp44
    tmp168 = tmp141 + tmp10
    tmp169 = tmp168 * tmp20
    tmp170 = tmp169 * tmp8
    tmp171 = tmp10 - tmp170
    tmp172 = tmp14 * tmp171
    tmp173 = tmp137 + tmp172
    tmp174 = tmp173 + tmp157
    tmp175 = tmp174 + tmp44
    tmp176 = tmp63 * tmp136
    tmp177 = tmp66 * tmp144
    tmp178 = tmp176 + tmp177
    tmp179 = tmp70 * tmp156
    tmp180 = tmp178 + tmp179
    tmp181 = tmp180 + tmp75
    tmp182 = tmp63 * tmp163
    tmp183 = tmp182 + tmp177
    tmp184 = tmp183 + tmp179
    tmp185 = tmp184 + tmp75
    tmp186 = tmp66 * tmp171
    tmp187 = tmp176 + tmp186
    tmp188 = tmp187 + tmp179
    tmp189 = tmp188 + tmp75
    tmp190 = tmp86 * tmp136
    tmp191 = tmp89 * tmp144
    tmp192 = tmp190 + tmp191
    tmp193 = tmp93 * tmp156
    tmp194 = tmp192 + tmp193
    tmp195 = tmp194 + tmp98
    tmp196 = tmp86 * tmp163
    tmp197 = tmp196 + tmp191
    tmp198 = tmp197 + tmp193
    tmp199 = tmp198 + tmp98
    tmp200 = tmp89 * tmp171
    tmp201 = tmp190 + tmp200
    tmp202 = tmp201 + tmp193
    tmp203 = tmp202 + tmp98
    tmp204 = tmp109 * tmp136
    tmp205 = tmp112 * tmp144
    tmp206 = tmp204 + tmp205
    tmp207 = tmp116 * tmp156
    tmp208 = tmp206 + tmp207
    tmp209 = tmp208 + tmp121
    tmp210 = tmp109 * tmp163
    tmp211 = tmp210 + tmp205
    tmp212 = tmp211 + tmp207
    tmp213 = tmp212 + tmp121
    tmp214 = tmp112 * tmp171
    tmp215 = tmp204 + tmp214
    tmp216 = tmp215 + tmp207
    tmp217 = tmp216 + tmp121
    tmp220 = tl_math.abs(tmp76)
    tmp221 = tl.full([1], 1e-12, tl.float64)
    tmp222 = tmp220 > tmp221
    tmp223 = tl.where(tmp222, tmp76, tmp10)
    tmp224 = (tmp45 / tmp223)
    tmp225 = tmp219 * tmp224
    tmp228 = (tmp99 / tmp223)
    tmp229 = tmp227 * tmp228
    tmp230 = tmp225 + tmp229
    tmp233 = (tmp122 / tmp223)
    tmp234 = tmp232 * tmp233
    tmp235 = tmp230 + tmp234
    tmp238 = (tmp76 / tmp223)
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
    tmp257 = tmp256 > tmp221
    tmp258 = tl.where(tmp257, tmp240, tmp10)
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
    tmp292 = tl_math.abs(tmp80)
    tmp293 = tmp292 > tmp221
    tmp294 = tl.where(tmp293, tmp80, tmp10)
    tmp295 = (tmp53 / tmp294)
    tmp296 = tmp219 * tmp295
    tmp297 = (tmp103 / tmp294)
    tmp298 = tmp227 * tmp297
    tmp299 = tmp296 + tmp298
    tmp300 = (tmp126 / tmp294)
    tmp301 = tmp232 * tmp300
    tmp302 = tmp299 + tmp301
    tmp303 = (tmp80 / tmp294)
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
    tmp314 = tmp313 > tmp221
    tmp315 = tl.where(tmp314, tmp305, tmp10)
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
    tmp333 = tl_math.abs(tmp84)
    tmp334 = tmp333 > tmp221
    tmp335 = tl.where(tmp334, tmp84, tmp10)
    tmp336 = (tmp61 / tmp335)
    tmp337 = tmp219 * tmp336
    tmp338 = (tmp107 / tmp335)
    tmp339 = tmp227 * tmp338
    tmp340 = tmp337 + tmp339
    tmp341 = (tmp130 / tmp335)
    tmp342 = tmp232 * tmp341
    tmp343 = tmp340 + tmp342
    tmp344 = (tmp84 / tmp335)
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
    tmp355 = tmp354 > tmp221
    tmp356 = tl.where(tmp355, tmp346, tmp10)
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
    tmp374 = tl_math.abs(tmp181)
    tmp375 = tmp374 > tmp221
    tmp376 = tl.where(tmp375, tmp181, tmp10)
    tmp377 = (tmp159 / tmp376)
    tmp378 = tmp219 * tmp377
    tmp379 = (tmp195 / tmp376)
    tmp380 = tmp227 * tmp379
    tmp381 = tmp378 + tmp380
    tmp382 = (tmp209 / tmp376)
    tmp383 = tmp232 * tmp382
    tmp384 = tmp381 + tmp383
    tmp385 = (tmp181 / tmp376)
    tmp386 = tmp237 * tmp385
    tmp387 = tmp384 + tmp386
    tmp388 = tmp242 * tmp377
    tmp389 = tmp245 * tmp379
    tmp390 = tmp388 + tmp389
    tmp391 = tmp249 * tmp382
    tmp392 = tmp390 + tmp391
    tmp393 = tmp253 * tmp385
    tmp394 = tmp392 + tmp393
    tmp395 = tl_math.abs(tmp387)
    tmp396 = tmp395 > tmp221
    tmp397 = tl.where(tmp396, tmp387, tmp10)
    tmp398 = (tmp394 / tmp397)
    tmp399 = tmp261 * tmp377
    tmp400 = tmp264 * tmp379
    tmp401 = tmp399 + tmp400
    tmp402 = tmp268 * tmp382
    tmp403 = tmp401 + tmp402
    tmp404 = tmp272 * tmp385
    tmp405 = tmp403 + tmp404
    tmp406 = (tmp405 / tmp397)
    tmp407 = tmp277 * tmp377
    tmp408 = tmp280 * tmp379
    tmp409 = tmp407 + tmp408
    tmp410 = tmp284 * tmp382
    tmp411 = tmp409 + tmp410
    tmp412 = tmp288 * tmp385
    tmp413 = tmp411 + tmp412
    tmp414 = (tmp413 / tmp397)
    tmp415 = tl_math.abs(tmp185)
    tmp416 = tmp415 > tmp221
    tmp417 = tl.where(tmp416, tmp185, tmp10)
    tmp418 = (tmp167 / tmp417)
    tmp419 = tmp219 * tmp418
    tmp420 = (tmp199 / tmp417)
    tmp421 = tmp227 * tmp420
    tmp422 = tmp419 + tmp421
    tmp423 = (tmp213 / tmp417)
    tmp424 = tmp232 * tmp423
    tmp425 = tmp422 + tmp424
    tmp426 = (tmp185 / tmp417)
    tmp427 = tmp237 * tmp426
    tmp428 = tmp425 + tmp427
    tmp429 = tmp242 * tmp418
    tmp430 = tmp245 * tmp420
    tmp431 = tmp429 + tmp430
    tmp432 = tmp249 * tmp423
    tmp433 = tmp431 + tmp432
    tmp434 = tmp253 * tmp426
    tmp435 = tmp433 + tmp434
    tmp436 = tl_math.abs(tmp428)
    tmp437 = tmp436 > tmp221
    tmp438 = tl.where(tmp437, tmp428, tmp10)
    tmp439 = (tmp435 / tmp438)
    tmp440 = tmp261 * tmp418
    tmp441 = tmp264 * tmp420
    tmp442 = tmp440 + tmp441
    tmp443 = tmp268 * tmp423
    tmp444 = tmp442 + tmp443
    tmp445 = tmp272 * tmp426
    tmp446 = tmp444 + tmp445
    tmp447 = (tmp446 / tmp438)
    tmp448 = tmp277 * tmp418
    tmp449 = tmp280 * tmp420
    tmp450 = tmp448 + tmp449
    tmp451 = tmp284 * tmp423
    tmp452 = tmp450 + tmp451
    tmp453 = tmp288 * tmp426
    tmp454 = tmp452 + tmp453
    tmp455 = (tmp454 / tmp438)
    tmp456 = tl_math.abs(tmp189)
    tmp457 = tmp456 > tmp221
    tmp458 = tl.where(tmp457, tmp189, tmp10)
    tmp459 = (tmp175 / tmp458)
    tmp460 = tmp219 * tmp459
    tmp461 = (tmp203 / tmp458)
    tmp462 = tmp227 * tmp461
    tmp463 = tmp460 + tmp462
    tmp464 = (tmp217 / tmp458)
    tmp465 = tmp232 * tmp464
    tmp466 = tmp463 + tmp465
    tmp467 = (tmp189 / tmp458)
    tmp468 = tmp237 * tmp467
    tmp469 = tmp466 + tmp468
    tmp470 = tmp242 * tmp459
    tmp471 = tmp245 * tmp461
    tmp472 = tmp470 + tmp471
    tmp473 = tmp249 * tmp464
    tmp474 = tmp472 + tmp473
    tmp475 = tmp253 * tmp467
    tmp476 = tmp474 + tmp475
    tmp477 = tl_math.abs(tmp469)
    tmp478 = tmp477 > tmp221
    tmp479 = tl.where(tmp478, tmp469, tmp10)
    tmp480 = (tmp476 / tmp479)
    tmp481 = tmp261 * tmp459
    tmp482 = tmp264 * tmp461
    tmp483 = tmp481 + tmp482
    tmp484 = tmp268 * tmp464
    tmp485 = tmp483 + tmp484
    tmp486 = tmp272 * tmp467
    tmp487 = tmp485 + tmp486
    tmp488 = (tmp487 / tmp479)
    tmp489 = tmp277 * tmp459
    tmp490 = tmp280 * tmp461
    tmp491 = tmp489 + tmp490
    tmp492 = tmp284 * tmp464
    tmp493 = tmp491 + tmp492
    tmp494 = tmp288 * tmp467
    tmp495 = tmp493 + tmp494
    tmp496 = (tmp495 / tmp479)
    tl.store(out_ptr25 + (x0), tmp259, xmask)
    tl.store(out_ptr26 + (x0), tmp275, xmask)
    tl.store(out_ptr27 + (x0), tmp291, xmask)
    tl.store(out_ptr29 + (x0), tmp316, xmask)
    tl.store(out_ptr30 + (x0), tmp324, xmask)
    tl.store(out_ptr31 + (x0), tmp332, xmask)
    tl.store(out_ptr33 + (x0), tmp357, xmask)
    tl.store(out_ptr34 + (x0), tmp365, xmask)
    tl.store(out_ptr35 + (x0), tmp373, xmask)
    tl.store(out_ptr37 + (x0), tmp398, xmask)
    tl.store(out_ptr38 + (x0), tmp406, xmask)
    tl.store(out_ptr39 + (x0), tmp414, xmask)
    tl.store(out_ptr41 + (x0), tmp439, xmask)
    tl.store(out_ptr42 + (x0), tmp447, xmask)
    tl.store(out_ptr43 + (x0), tmp455, xmask)
    tl.store(out_ptr45 + (x0), tmp480, xmask)
    tl.store(out_ptr46 + (x0), tmp488, xmask)
    tl.store(out_ptr47 + (x0), tmp496, xmask)
''', device_str='cuda')


# kernel path: /data2/syq/stereo-oidn-seven-comparison-20261022/inductor/2a/c2afqj3mq35mnufsnhl3ptm6wnmxgwdfip74ffhal7fosb6p3x4d.py
# Topologically Sorted Source Nodes: [abs_30, gt_36, where_28, truediv_124, mul_463, truediv_125, mul_464, add_345, truediv_126, mul_465, add_346, truediv_127, mul_466, t_88, mul_475, mul_476, add_354, mul_477, add_355, mul_478, add_356, abs_31, gt_37, where_29, truediv_128, mul_467, mul_468, add_348, mul_469, add_349, mul_470, t_89, truediv_129, mul_471, mul_472, add_351, mul_473, add_352, mul_474, t_90, truediv_130, abs_32, gt_38, where_30, truediv_133, mul_497, truediv_134, mul_498, add_370, truediv_135, mul_499, add_371, truediv_136, mul_500, t_95, mul_509, mul_510, add_379, mul_511, add_380, mul_512, add_381, abs_33, gt_39, where_31, truediv_137, mul_501, mul_502, add_373, mul_503, add_374, mul_504, t_96, truediv_138, mul_505, mul_506, add_376, mul_507, add_377, mul_508, t_97, truediv_139, abs_34, gt_40, where_32, truediv_142, mul_531, truediv_143, mul_532, add_395, truediv_144, mul_533, add_396, truediv_145, mul_534, t_102, mul_543, mul_544, add_404, mul_545, add_405, mul_546, add_406, abs_35, gt_41, where_33, truediv_146, mul_535, mul_536, add_398, mul_537, add_399, mul_538, t_103, truediv_147, mul_539, mul_540, add_401, mul_541, add_402, mul_542, t_104, truediv_148], Original ATen: [aten.abs, aten.gt, aten.scalar_tensor, aten.where, aten.div, aten.mul, aten.add]
# Source node to ATen node mapping:
#   abs_30 => abs_44
#   abs_31 => abs_45
#   abs_32 => abs_46
#   abs_33 => abs_47
#   abs_34 => abs_48
#   abs_35 => abs_49
#   add_345 => add_345
#   add_346 => add_346
#   add_348 => add_348
#   add_349 => add_349
#   add_351 => add_351
#   add_352 => add_352
#   add_354 => add_354
#   add_355 => add_355
#   add_356 => add_356
#   add_370 => add_370
#   add_371 => add_371
#   add_373 => add_373
#   add_374 => add_374
#   add_376 => add_376
#   add_377 => add_377
#   add_379 => add_379
#   add_380 => add_380
#   add_381 => add_381
#   add_395 => add_395
#   add_396 => add_396
#   add_398 => add_398
#   add_399 => add_399
#   add_401 => add_401
#   add_402 => add_402
#   add_404 => add_404
#   add_405 => add_405
#   add_406 => add_406
#   gt_36 => gt_36
#   gt_37 => gt_37
#   gt_38 => gt_38
#   gt_39 => gt_39
#   gt_40 => gt_40
#   gt_41 => gt_41
#   mul_463 => mul_477
#   mul_464 => mul_478
#   mul_465 => mul_479
#   mul_466 => mul_480
#   mul_467 => mul_481
#   mul_468 => mul_482
#   mul_469 => mul_483
#   mul_470 => mul_484
#   mul_471 => mul_485
#   mul_472 => mul_486
#   mul_473 => mul_487
#   mul_474 => mul_488
#   mul_475 => mul_489
#   mul_476 => mul_490
#   mul_477 => mul_491
#   mul_478 => mul_492
#   mul_497 => mul_511
#   mul_498 => mul_512
#   mul_499 => mul_513
#   mul_500 => mul_514
#   mul_501 => mul_515
#   mul_502 => mul_516
#   mul_503 => mul_517
#   mul_504 => mul_518
#   mul_505 => mul_519
#   mul_506 => mul_520
#   mul_507 => mul_521
#   mul_508 => mul_522
#   mul_509 => mul_523
#   mul_510 => mul_524
#   mul_511 => mul_525
#   mul_512 => mul_526
#   mul_531 => mul_545
#   mul_532 => mul_546
#   mul_533 => mul_547
#   mul_534 => mul_548
#   mul_535 => mul_549
#   mul_536 => mul_550
#   mul_537 => mul_551
#   mul_538 => mul_552
#   mul_539 => mul_553
#   mul_540 => mul_554
#   mul_541 => mul_555
#   mul_542 => mul_556
#   mul_543 => mul_557
#   mul_544 => mul_558
#   mul_545 => mul_559
#   mul_546 => mul_560
#   t_102 => add_397
#   t_103 => add_400
#   t_104 => add_403
#   t_88 => add_347
#   t_89 => add_350
#   t_90 => add_353
#   t_95 => add_372
#   t_96 => add_375
#   t_97 => add_378
#   truediv_124 => div_124
#   truediv_125 => div_125
#   truediv_126 => div_126
#   truediv_127 => div_127
#   truediv_128 => div_128
#   truediv_129 => div_129
#   truediv_130 => div_130
#   truediv_133 => div_133
#   truediv_134 => div_134
#   truediv_135 => div_135
#   truediv_136 => div_136
#   truediv_137 => div_137
#   truediv_138 => div_138
#   truediv_139 => div_139
#   truediv_142 => div_142
#   truediv_143 => div_143
#   truediv_144 => div_144
#   truediv_145 => div_145
#   truediv_146 => div_146
#   truediv_147 => div_147
#   truediv_148 => div_148
#   where_28 => full_default_58, where_43
#   where_29 => full_default_59, where_44
#   where_30 => full_default_61, where_45
#   where_31 => full_default_62, where_46
#   where_32 => full_default_64, where_47
#   where_33 => full_default_65, where_48
# Graph fragment:
#   %abs_44 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_344,), kwargs = {})
#   %gt_36 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_44, 1e-12), kwargs = {})
#   %full_default_58 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_43 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_36, %add_344, %full_default_58), kwargs = {})
#   %div_124 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_335, %where_43), kwargs = {})
#   %mul_477 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_880, %div_124), kwargs = {})
#   %div_125 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_338, %where_43), kwargs = {})
#   %mul_478 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_882, %div_125), kwargs = {})
#   %add_345 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_477, %mul_478), kwargs = {})
#   %div_126 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_341, %where_43), kwargs = {})
#   %mul_479 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_884, %div_126), kwargs = {})
#   %add_346 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_345, %mul_479), kwargs = {})
#   %div_127 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_344, %where_43), kwargs = {})
#   %mul_480 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_886, %div_127), kwargs = {})
#   %add_347 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_346, %mul_480), kwargs = {})
#   %mul_489 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_904, %div_124), kwargs = {})
#   %mul_490 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_906, %div_125), kwargs = {})
#   %add_354 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_489, %mul_490), kwargs = {})
#   %mul_491 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_908, %div_126), kwargs = {})
#   %add_355 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_354, %mul_491), kwargs = {})
#   %mul_492 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_910, %div_127), kwargs = {})
#   %add_356 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_355, %mul_492), kwargs = {})
#   %abs_45 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_356,), kwargs = {})
#   %gt_37 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_45, 1e-12), kwargs = {})
#   %full_default_59 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_44 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_37, %add_356, %full_default_59), kwargs = {})
#   %div_128 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_347, %where_44), kwargs = {})
#   %mul_481 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_888, %div_124), kwargs = {})
#   %mul_482 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_890, %div_125), kwargs = {})
#   %add_348 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_481, %mul_482), kwargs = {})
#   %mul_483 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_892, %div_126), kwargs = {})
#   %add_349 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_348, %mul_483), kwargs = {})
#   %mul_484 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_894, %div_127), kwargs = {})
#   %add_350 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_349, %mul_484), kwargs = {})
#   %div_129 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_350, %where_44), kwargs = {})
#   %mul_485 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_896, %div_124), kwargs = {})
#   %mul_486 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_898, %div_125), kwargs = {})
#   %add_351 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_485, %mul_486), kwargs = {})
#   %mul_487 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_900, %div_126), kwargs = {})
#   %add_352 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_351, %mul_487), kwargs = {})
#   %mul_488 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_902, %div_127), kwargs = {})
#   %add_353 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_352, %mul_488), kwargs = {})
#   %div_130 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_353, %where_44), kwargs = {})
#   %abs_46 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_369,), kwargs = {})
#   %gt_38 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_46, 1e-12), kwargs = {})
#   %full_default_61 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_45 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_38, %add_369, %full_default_61), kwargs = {})
#   %div_133 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_360, %where_45), kwargs = {})
#   %mul_511 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_944, %div_133), kwargs = {})
#   %div_134 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_363, %where_45), kwargs = {})
#   %mul_512 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_946, %div_134), kwargs = {})
#   %add_370 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_511, %mul_512), kwargs = {})
#   %div_135 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_366, %where_45), kwargs = {})
#   %mul_513 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_948, %div_135), kwargs = {})
#   %add_371 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_370, %mul_513), kwargs = {})
#   %div_136 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_369, %where_45), kwargs = {})
#   %mul_514 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_950, %div_136), kwargs = {})
#   %add_372 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_371, %mul_514), kwargs = {})
#   %mul_523 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_968, %div_133), kwargs = {})
#   %mul_524 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_970, %div_134), kwargs = {})
#   %add_379 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_523, %mul_524), kwargs = {})
#   %mul_525 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_972, %div_135), kwargs = {})
#   %add_380 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_379, %mul_525), kwargs = {})
#   %mul_526 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_974, %div_136), kwargs = {})
#   %add_381 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_380, %mul_526), kwargs = {})
#   %abs_47 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_381,), kwargs = {})
#   %gt_39 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_47, 1e-12), kwargs = {})
#   %full_default_62 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_46 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_39, %add_381, %full_default_62), kwargs = {})
#   %div_137 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_372, %where_46), kwargs = {})
#   %mul_515 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_952, %div_133), kwargs = {})
#   %mul_516 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_954, %div_134), kwargs = {})
#   %add_373 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_515, %mul_516), kwargs = {})
#   %mul_517 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_956, %div_135), kwargs = {})
#   %add_374 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_373, %mul_517), kwargs = {})
#   %mul_518 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_958, %div_136), kwargs = {})
#   %add_375 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_374, %mul_518), kwargs = {})
#   %div_138 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_375, %where_46), kwargs = {})
#   %mul_519 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_960, %div_133), kwargs = {})
#   %mul_520 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_962, %div_134), kwargs = {})
#   %add_376 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_519, %mul_520), kwargs = {})
#   %mul_521 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_964, %div_135), kwargs = {})
#   %add_377 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_376, %mul_521), kwargs = {})
#   %mul_522 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_966, %div_136), kwargs = {})
#   %add_378 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_377, %mul_522), kwargs = {})
#   %div_139 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_378, %where_46), kwargs = {})
#   %abs_48 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_394,), kwargs = {})
#   %gt_40 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_48, 1e-12), kwargs = {})
#   %full_default_64 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_47 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_40, %add_394, %full_default_64), kwargs = {})
#   %div_142 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_385, %where_47), kwargs = {})
#   %mul_545 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1008, %div_142), kwargs = {})
#   %div_143 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_388, %where_47), kwargs = {})
#   %mul_546 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1010, %div_143), kwargs = {})
#   %add_395 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_545, %mul_546), kwargs = {})
#   %div_144 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_391, %where_47), kwargs = {})
#   %mul_547 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1012, %div_144), kwargs = {})
#   %add_396 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_395, %mul_547), kwargs = {})
#   %div_145 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_394, %where_47), kwargs = {})
#   %mul_548 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1014, %div_145), kwargs = {})
#   %add_397 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_396, %mul_548), kwargs = {})
#   %mul_557 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1032, %div_142), kwargs = {})
#   %mul_558 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1034, %div_143), kwargs = {})
#   %add_404 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_557, %mul_558), kwargs = {})
#   %mul_559 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1036, %div_144), kwargs = {})
#   %add_405 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_404, %mul_559), kwargs = {})
#   %mul_560 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1038, %div_145), kwargs = {})
#   %add_406 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_405, %mul_560), kwargs = {})
#   %abs_49 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_406,), kwargs = {})
#   %gt_41 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_49, 1e-12), kwargs = {})
#   %full_default_65 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_48 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_41, %add_406, %full_default_65), kwargs = {})
#   %div_146 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_397, %where_48), kwargs = {})
#   %mul_549 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1016, %div_142), kwargs = {})
#   %mul_550 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1018, %div_143), kwargs = {})
#   %add_398 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_549, %mul_550), kwargs = {})
#   %mul_551 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1020, %div_144), kwargs = {})
#   %add_399 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_398, %mul_551), kwargs = {})
#   %mul_552 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1022, %div_145), kwargs = {})
#   %add_400 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_399, %mul_552), kwargs = {})
#   %div_147 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_400, %where_48), kwargs = {})
#   %mul_553 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1024, %div_142), kwargs = {})
#   %mul_554 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1026, %div_143), kwargs = {})
#   %add_401 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_553, %mul_554), kwargs = {})
#   %mul_555 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1028, %div_144), kwargs = {})
#   %add_402 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_401, %mul_555), kwargs = {})
#   %mul_556 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1030, %div_145), kwargs = {})
#   %add_403 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_402, %mul_556), kwargs = {})
#   %div_148 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_403, %where_48), kwargs = {})
triton_poi_fused_abs_add_div_gt_mul_scalar_tensor_where_7 = async_compile.triton('triton_poi_fused_abs_add_div_gt_mul_scalar_tensor_where_7', '''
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
''', device_str='cuda')


# kernel path: /data2/syq/stereo-oidn-seven-comparison-20261022/inductor/y3/cy3wzcbavxjgurw666rmj4y4pa55jibg7umjaqm5owrax65x74dw.py
# Topologically Sorted Source Nodes: [tw, double_26, x_5, double_27, y_5, getitem_541, tn, tnlen, gt_16, and__22, sn, snlen, gt_17, and__23, clamp_min, tn_1, clamp_min_2, sn_1, mul_229, dot, ge_5, and__24, le_2, and__25, tf, mul_122, tolerance, le_3, good_1, sub_27, truediv_57, clamp_2, truediv_58, sub_28, clamp_3, mul_230, neg, truediv_59, exp, quality, where_13, getitem_229, isfinite_8, ge_8, and__30, lt_6, and__31, isfinite_9, all_7, and__32, sub_33, norm_7, sub_36, norm_8, fp_2, isfinite_10, and__33, gt_24, valid_2, and__37, getitem_331, getitem_332, eq_1, all_8, good_2, gt_25, and__39, sn_2, snlen_1, gt_26, and__40, clamp_min_3, sn_3, mul_335, dot_1, ge_9, and__41, le_4, and__42, sw_1, sub_38, delta_1, le_5, good_3, sub_39, truediv_88, clamp_7, truediv_89, sub_40, clamp_8, mul_336, neg_1, truediv_90, exp_1, quality_1, where_20, getitem_333, isfinite_11, ge_12, and__47, lt_9, and__48, isfinite_12, all_9, and__49, sub_45, norm_11, sub_48, norm_12, fp_3, isfinite_13, and__50, gt_33, valid_3, and__54, getitem_435, getitem_436, eq_2, all_10, good_4, gt_34, and__56, sn_4, snlen_2, gt_35, and__57, clamp_min_4, sn_5, mul_441, dot_2, ge_13, and__58, getitem_433, getitem_434, sub_49, rough_2, le_6, and__59, sw_2, sub_50, delta_2, le_7, good_5, sub_51, truediv_119, clamp_12, truediv_120, sub_52, clamp_13, mul_442, neg_2, truediv_121, exp_2, quality_2, where_27, getitem_437, isfinite_14, ge_16, and__64, lt_12, and__65, isfinite_15, all_11, and__66, sub_57, norm_15, sub_60, norm_16, fp_4, isfinite_16, and__67, gt_42, valid_4, and__71, getitem_539, getitem_540, eq_3, all_12, good_6, gt_43, and__73, sn_6, snlen_3, gt_44, and__74, clamp_min_5, sn_7, mul_547, dot_3, ge_17, and__75, getitem_537, getitem_538, sub_61, rough_3, le_8, and__76, sw_3, sub_62, delta_3, le_9, good_7, sub_63, truediv_150, clamp_17, truediv_151, sub_64, clamp_18, mul_548, neg_3, truediv_152, exp_3, quality_3, where_34, mul_653, mul_654, add_484, mul_655, add_485, ones_like_19, mul_656, add_486, mul_657, mul_658, add_487, mul_659, add_488, mul_660, add_489, mul_661, mul_662, add_490, mul_663, add_491, mul_664, add_492, mul_665, mul_666, add_493, mul_667, add_494, mul_668, den_1, isfinite_17, ge_18, and__78, lt_13, and__79, isfinite_18, all_13, and__80, add_434, truediv_162, mul_585, sub_67, mul_587, truediv_163, mul_586, sub_68, mul_588, add_435, double_29, mul_589, add_436, ones_like_17, mul_590, t_112, mul_599, mul_600, add_444, mul_601, add_445, mul_602, t_115, abs_39, gt_47, where_37, truediv_164, mul_603, mul_591, mul_592, add_438, mul_593, add_439, mul_594, t_113, truediv_165, mul_604, add_447, mul_595, mul_596, add_441, mul_597, add_442, mul_598, t_114, truediv_166, mul_605, add_448, truediv_167, mul_606, t_116, mul_615, mul_616, add_456, mul_617, add_457, mul_618, add_458, abs_40, gt_48, where_38, truediv_168, mul_607, mul_608, add_450, mul_609, add_451, mul_610, t_117, truediv_169, mul_611, mul_612, add_453, mul_613, add_454, mul_614, t_118, truediv_170, truediv_171, mul_619, sub_70, mul_621, add_459, truediv_172, mul_620, sub_71, mul_622, add_460, double_30, mul_623, add_461, ones_like_18, mul_624, t_119, mul_633, mul_634, add_469, mul_635, add_470, mul_636, t_122, abs_41, gt_49, where_39, truediv_173, mul_637, mul_625, mul_626, add_463, mul_627, add_464, mul_628, t_120, truediv_174, mul_638, add_472, mul_629, mul_630, add_466, mul_631, add_467, mul_632, t_121, truediv_175, mul_639, add_473, truediv_176, mul_640, t_123, mul_649, mul_650, add_481, mul_651, add_482, mul_652, add_483, abs_42, gt_50, where_40, truediv_177, mul_641, mul_642, add_475, mul_643, add_476, mul_644, t_124, truediv_178, mul_645, mul_646, add_478, mul_647, add_479, mul_648, t_125, truediv_179], Original ATen: [aten._to_copy, aten.add, aten.index, aten.linalg_vector_norm, aten.gt, aten.bitwise_and, aten.clamp_min, aten.div, aten.mul, aten.sum, aten.ge, aten.le, aten.sub, aten.clamp, aten.rsub, aten.neg, aten.exp, aten.scalar_tensor, aten.where, aten.eq, aten.abs, aten.ne, aten.lt, aten.all, aten.maximum, aten.ones_like]
# Source node to ATen node mapping:
#   abs_39 => abs_56
#   abs_40 => abs_57
#   abs_41 => abs_58
#   abs_42 => abs_59
#   add_434 => add_434
#   add_435 => add_435
#   add_436 => add_436
#   add_438 => add_438
#   add_439 => add_439
#   add_441 => add_441
#   add_442 => add_442
#   add_444 => add_444
#   add_445 => add_445
#   add_447 => add_447
#   add_448 => add_448
#   add_450 => add_450
#   add_451 => add_451
#   add_453 => add_453
#   add_454 => add_454
#   add_456 => add_456
#   add_457 => add_457
#   add_458 => add_458
#   add_459 => add_459
#   add_460 => add_460
#   add_461 => add_461
#   add_463 => add_463
#   add_464 => add_464
#   add_466 => add_466
#   add_467 => add_467
#   add_469 => add_469
#   add_470 => add_470
#   add_472 => add_472
#   add_473 => add_473
#   add_475 => add_475
#   add_476 => add_476
#   add_478 => add_478
#   add_479 => add_479
#   add_481 => add_481
#   add_482 => add_482
#   add_483 => add_483
#   add_484 => add_484
#   add_485 => add_485
#   add_486 => add_486
#   add_487 => add_487
#   add_488 => add_488
#   add_489 => add_489
#   add_490 => add_490
#   add_491 => add_491
#   add_492 => add_492
#   add_493 => add_493
#   add_494 => add_494
#   all_10 => any_10, logical_not_18, logical_not_19
#   all_11 => any_11, logical_not_20, logical_not_21
#   all_12 => any_12, logical_not_22, logical_not_23
#   all_13 => any_13, logical_not_24, logical_not_25
#   all_7 => any_7, logical_not_12, logical_not_13
#   all_8 => any_8, logical_not_14, logical_not_15
#   all_9 => any_9, logical_not_16, logical_not_17
#   and__22 => bitwise_and_22
#   and__23 => bitwise_and_23
#   and__24 => bitwise_and_24
#   and__25 => bitwise_and_25
#   and__30 => bitwise_and_30
#   and__31 => bitwise_and_31
#   and__32 => bitwise_and_32
#   and__33 => bitwise_and_33
#   and__37 => bitwise_and_37
#   and__39 => bitwise_and_39
#   and__40 => bitwise_and_40
#   and__41 => bitwise_and_41
#   and__42 => bitwise_and_42
#   and__47 => bitwise_and_47
#   and__48 => bitwise_and_48
#   and__49 => bitwise_and_49
#   and__50 => bitwise_and_50
#   and__54 => bitwise_and_54
#   and__56 => bitwise_and_56
#   and__57 => bitwise_and_57
#   and__58 => bitwise_and_58
#   and__59 => bitwise_and_59
#   and__64 => bitwise_and_64
#   and__65 => bitwise_and_65
#   and__66 => bitwise_and_66
#   and__67 => bitwise_and_67
#   and__71 => bitwise_and_71
#   and__73 => bitwise_and_73
#   and__74 => bitwise_and_74
#   and__75 => bitwise_and_75
#   and__76 => bitwise_and_76
#   and__78 => bitwise_and_78
#   and__79 => bitwise_and_79
#   and__80 => bitwise_and_80
#   clamp_12 => clamp_max_12, clamp_min_17
#   clamp_13 => clamp_max_13, clamp_min_18
#   clamp_17 => clamp_max_17, clamp_min_23
#   clamp_18 => clamp_max_18, clamp_min_24
#   clamp_2 => clamp_max_2, clamp_min_5
#   clamp_3 => clamp_max_3, clamp_min_6
#   clamp_7 => clamp_max_7, clamp_min_11
#   clamp_8 => clamp_max_8, clamp_min_12
#   clamp_min => clamp_min
#   clamp_min_2 => clamp_min_4
#   clamp_min_3 => clamp_min_10
#   clamp_min_4 => clamp_min_16
#   clamp_min_5 => clamp_min_22
#   delta_1 => pow_21, pow_22, sum_13
#   delta_2 => pow_29, pow_30, sum_18
#   delta_3 => pow_37, pow_38, sum_23
#   den_1 => add_495
#   dot => sum_7
#   dot_1 => sum_12
#   dot_2 => sum_17
#   dot_3 => sum_22
#   double_26 => convert_element_type_42
#   double_27 => convert_element_type_43
#   double_29 => convert_element_type_45
#   double_30 => convert_element_type_46
#   eq_1 => eq_18
#   eq_2 => eq_24
#   eq_3 => eq_30
#   exp => exp
#   exp_1 => exp_1
#   exp_2 => exp_2
#   exp_3 => exp_3
#   fp_2 => maximum_2
#   fp_3 => maximum_3
#   fp_4 => maximum_4
#   ge_12 => ge_12
#   ge_13 => ge_13
#   ge_16 => ge_16
#   ge_17 => ge_17
#   ge_18 => ge_18
#   ge_5 => ge_5
#   ge_8 => ge_8
#   ge_9 => ge_9
#   getitem_229 => index_8
#   getitem_331 => index_12
#   getitem_332 => index_13
#   getitem_333 => index_14
#   getitem_433 => index_16
#   getitem_434 => index_17
#   getitem_435 => index_18
#   getitem_436 => index_19
#   getitem_437 => index_20
#   getitem_537 => index_22
#   getitem_538 => index_23
#   getitem_539 => index_24
#   getitem_540 => index_25
#   getitem_541 => index_26
#   good_1 => bitwise_and_26
#   good_2 => bitwise_and_38
#   good_3 => bitwise_and_43
#   good_4 => bitwise_and_55
#   good_5 => bitwise_and_60
#   good_6 => bitwise_and_72
#   good_7 => bitwise_and_77
#   gt_16 => gt_16
#   gt_17 => gt_17
#   gt_24 => gt_24
#   gt_25 => gt_25
#   gt_26 => gt_26
#   gt_33 => gt_33
#   gt_34 => gt_34
#   gt_35 => gt_35
#   gt_42 => gt_42
#   gt_43 => gt_43
#   gt_44 => gt_44
#   gt_47 => gt_47
#   gt_48 => gt_48
#   gt_49 => gt_49
#   gt_50 => gt_50
#   isfinite_10 => abs_32, eq_17, mul_345, ne_10
#   isfinite_11 => abs_40, eq_21, mul_452, ne_11
#   isfinite_12 => abs_41, eq_22, mul_453, ne_12
#   isfinite_13 => abs_42, eq_23, mul_454, ne_13
#   isfinite_14 => abs_50, eq_27, mul_561, ne_14
#   isfinite_15 => abs_51, eq_28, mul_562, ne_15
#   isfinite_16 => abs_52, eq_29, mul_563, ne_16
#   isfinite_17 => abs_60, eq_33, mul_670, ne_17
#   isfinite_18 => abs_61, eq_34, mul_671, ne_18
#   isfinite_8 => abs_30, eq_15, mul_343, ne_8
#   isfinite_9 => abs_31, eq_16, mul_344, ne_9
#   le_2 => le_2
#   le_3 => le_3
#   le_4 => le_4
#   le_5 => le_5
#   le_6 => le_6
#   le_7 => le_7
#   le_8 => le_8
#   le_9 => le_9
#   lt_12 => lt_12
#   lt_13 => lt_13
#   lt_6 => lt_6
#   lt_9 => lt_9
#   mul_122 => mul_127
#   mul_229 => mul_237
#   mul_230 => mul_238
#   mul_335 => mul_346
#   mul_336 => mul_347
#   mul_441 => mul_455
#   mul_442 => mul_456
#   mul_547 => mul_564
#   mul_548 => mul_565
#   mul_585 => mul_602
#   mul_586 => mul_603
#   mul_587 => mul_604
#   mul_588 => mul_605
#   mul_589 => mul_606
#   mul_590 => mul_607
#   mul_591 => mul_608
#   mul_592 => mul_609
#   mul_593 => mul_610
#   mul_594 => mul_611
#   mul_595 => mul_612
#   mul_596 => mul_613
#   mul_597 => mul_614
#   mul_598 => mul_615
#   mul_599 => mul_616
#   mul_600 => mul_617
#   mul_601 => mul_618
#   mul_602 => mul_619
#   mul_603 => mul_620
#   mul_604 => mul_621
#   mul_605 => mul_622
#   mul_606 => mul_623
#   mul_607 => mul_624
#   mul_608 => mul_625
#   mul_609 => mul_626
#   mul_610 => mul_627
#   mul_611 => mul_628
#   mul_612 => mul_629
#   mul_613 => mul_630
#   mul_614 => mul_631
#   mul_615 => mul_632
#   mul_616 => mul_633
#   mul_617 => mul_634
#   mul_618 => mul_635
#   mul_619 => mul_636
#   mul_620 => mul_637
#   mul_621 => mul_638
#   mul_622 => mul_639
#   mul_623 => mul_640
#   mul_624 => mul_641
#   mul_625 => mul_642
#   mul_626 => mul_643
#   mul_627 => mul_644
#   mul_628 => mul_645
#   mul_629 => mul_646
#   mul_630 => mul_647
#   mul_631 => mul_648
#   mul_632 => mul_649
#   mul_633 => mul_650
#   mul_634 => mul_651
#   mul_635 => mul_652
#   mul_636 => mul_653
#   mul_637 => mul_654
#   mul_638 => mul_655
#   mul_639 => mul_656
#   mul_640 => mul_657
#   mul_641 => mul_658
#   mul_642 => mul_659
#   mul_643 => mul_660
#   mul_644 => mul_661
#   mul_645 => mul_662
#   mul_646 => mul_663
#   mul_647 => mul_664
#   mul_648 => mul_665
#   mul_649 => mul_666
#   mul_650 => mul_667
#   mul_651 => mul_668
#   mul_652 => mul_669
#   mul_653 => mul_673
#   mul_654 => mul_674
#   mul_655 => mul_675
#   mul_656 => mul_676
#   mul_657 => mul_677
#   mul_658 => mul_678
#   mul_659 => mul_679
#   mul_660 => mul_680
#   mul_661 => mul_681
#   mul_662 => mul_682
#   mul_663 => mul_683
#   mul_664 => mul_684
#   mul_665 => mul_685
#   mul_666 => mul_686
#   mul_667 => mul_687
#   mul_668 => mul_688
#   neg => neg
#   neg_1 => neg_1
#   neg_2 => neg_2
#   neg_3 => neg_3
#   norm_11 => pow_23, pow_24, sum_14
#   norm_12 => pow_25, pow_26, sum_15
#   norm_15 => pow_31, pow_32, sum_19
#   norm_16 => pow_33, pow_34, sum_20
#   norm_7 => pow_15, pow_16, sum_9
#   norm_8 => pow_17, pow_18, sum_10
#   ones_like_17 => full_default_73
#   ones_like_18 => full_default_76
#   ones_like_19 => full_default_79
#   quality => mul_239
#   quality_1 => mul_348
#   quality_2 => mul_457
#   quality_3 => mul_566
#   rough_2 => abs_43
#   rough_3 => abs_53
#   sn => index_3
#   sn_1 => div_56
#   sn_2 => index_9
#   sn_3 => div_87
#   sn_4 => index_15
#   sn_5 => div_118
#   sn_6 => index_21
#   sn_7 => div_149
#   snlen => pow_11, pow_12, sum_6
#   snlen_1 => pow_19, pow_20, sum_11
#   snlen_2 => pow_27, pow_28, sum_16
#   snlen_3 => pow_35, pow_36, sum_21
#   sub_27 => sub_27
#   sub_28 => sub_28
#   sub_33 => sub_33
#   sub_36 => sub_36
#   sub_38 => sub_38
#   sub_39 => sub_39
#   sub_40 => sub_40
#   sub_45 => sub_45
#   sub_48 => sub_48
#   sub_49 => sub_49
#   sub_50 => sub_50
#   sub_51 => sub_51
#   sub_52 => sub_52
#   sub_57 => sub_57
#   sub_60 => sub_60
#   sub_61 => sub_61
#   sub_62 => sub_62
#   sub_63 => sub_63
#   sub_64 => sub_64
#   sub_67 => sub_67
#   sub_68 => sub_68
#   sub_70 => sub_70
#   sub_71 => sub_71
#   sw_1 => convert_element_type_23
#   sw_2 => convert_element_type_31
#   sw_3 => convert_element_type_39
#   t_112 => add_437
#   t_113 => add_440
#   t_114 => add_443
#   t_115 => add_446
#   t_116 => add_449
#   t_117 => add_452
#   t_118 => add_455
#   t_119 => add_462
#   t_120 => add_465
#   t_121 => add_468
#   t_122 => add_471
#   t_123 => add_474
#   t_124 => add_477
#   t_125 => add_480
#   tf => convert_element_type_6
#   tn => index_1
#   tn_1 => div_28
#   tnlen => pow_5, pow_6, sum_3
#   tolerance => clamp_min_1
#   truediv_119 => div_119
#   truediv_120 => div_120
#   truediv_121 => div_121
#   truediv_150 => div_150
#   truediv_151 => div_151
#   truediv_152 => div_152
#   truediv_162 => div_162
#   truediv_163 => div_163
#   truediv_164 => div_164
#   truediv_165 => div_165
#   truediv_166 => div_166
#   truediv_167 => div_167
#   truediv_168 => div_168
#   truediv_169 => div_169
#   truediv_170 => div_170
#   truediv_171 => div_171
#   truediv_172 => div_172
#   truediv_173 => div_173
#   truediv_174 => div_174
#   truediv_175 => div_175
#   truediv_176 => div_176
#   truediv_177 => div_177
#   truediv_178 => div_178
#   truediv_179 => div_179
#   truediv_57 => div_57
#   truediv_58 => div_58
#   truediv_59 => div_59
#   truediv_88 => div_88
#   truediv_89 => div_89
#   truediv_90 => div_90
#   tw => convert_element_type_5
#   valid_2 => bitwise_and_34
#   valid_3 => bitwise_and_51
#   valid_4 => bitwise_and_68
#   where_13 => full_default_30, where_22
#   where_20 => full_default_43, where_32
#   where_27 => full_default_56, where_42
#   where_34 => full_default_69, where_52
#   where_37 => full_default_74, where_55
#   where_38 => full_default_75, where_56
#   where_39 => full_default_77, where_57
#   where_40 => full_default_78, where_58
#   x_5 => add_408
#   y_5 => add_409
# Graph fragment:
#   %convert_element_type_5 : [num_users=7] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view, torch.float32), kwargs = {})
#   %convert_element_type_42 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg2_1, torch.float64), kwargs = {})
#   %add_408 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_42, 0.5), kwargs = {})
#   %convert_element_type_43 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%arg1_1, torch.float64), kwargs = {})
#   %add_409 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_43, 0.5), kwargs = {})
#   %index_26 : [num_users=7] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1047, [%arg1_1, %arg2_1]), kwargs = {})
#   %index_1 : [num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_233, [None, %arg1_1, %arg2_1]), kwargs = {})
#   %pow_5 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%index_1, 2), kwargs = {})
#   %sum_3 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_5, [0]), kwargs = {})
#   %pow_6 : [num_users=5] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_3, 0.5), kwargs = {})
#   %gt_16 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%pow_6, 1e-08), kwargs = {})
#   %bitwise_and_22 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_21, %gt_16), kwargs = {})
#   %index_3 : [num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_430, [None, %clamp_max_1, %clamp_max]), kwargs = {})
#   %pow_11 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%index_3, 2), kwargs = {})
#   %sum_6 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_11, [0]), kwargs = {})
#   %pow_12 : [num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_6, 0.5), kwargs = {})
#   %gt_17 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%pow_12, 1e-08), kwargs = {})
#   %bitwise_and_23 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_22, %gt_17), kwargs = {})
#   %clamp_min : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%pow_6, 1e-12), kwargs = {})
#   %div_28 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%index_1, %clamp_min), kwargs = {})
#   %clamp_min_4 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%pow_12, 1e-12), kwargs = {})
#   %div_56 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%index_3, %clamp_min_4), kwargs = {})
#   %mul_237 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_28, %div_56), kwargs = {})
#   %sum_7 : [num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_237, [0]), kwargs = {})
#   %ge_5 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%sum_7, 0.95), kwargs = {})
#   %bitwise_and_24 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_23, %ge_5), kwargs = {})
#   %le_2 : [num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_23, 0.1), kwargs = {})
#   %bitwise_and_25 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_24, %le_2), kwargs = {})
#   %convert_element_type_6 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%maximum, torch.float32), kwargs = {})
#   %mul_127 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_6, 1.5), kwargs = {})
#   %clamp_min_1 : [num_users=8] = call_function[target=torch.ops.aten.clamp_min.default](args = (%mul_127, 1e-08), kwargs = {})
#   %le_3 : [num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%pow_14, %clamp_min_1), kwargs = {})
#   %bitwise_and_26 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_25, %le_3), kwargs = {})
#   %sub_27 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sum_7, 0.95), kwargs = {})
#   %div_57 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_27, 0.05), kwargs = {})
#   %clamp_min_5 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_57, 0), kwargs = {})
#   %clamp_max_2 : [num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_5, 1), kwargs = {})
#   %div_58 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%abs_23, 0.1), kwargs = {})
#   %sub_28 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %div_58), kwargs = {})
#   %clamp_min_6 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_28, 0), kwargs = {})
#   %clamp_max_3 : [num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_6, 1), kwargs = {})
#   %mul_238 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_max_2, %clamp_max_3), kwargs = {})
#   %neg : [num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%pow_14,), kwargs = {})
#   %div_59 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg, %clamp_min_1), kwargs = {})
#   %exp : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%div_59,), kwargs = {})
#   %mul_239 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_238, %exp), kwargs = {})
#   %full_default_30 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_22 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_26, %mul_239, %full_default_30), kwargs = {})
#   %index_8 : [num_users=7] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_438, [%clamp_max_6, %clamp_max_5]), kwargs = {})
#   %eq_15 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_8, %index_8), kwargs = {})
#   %abs_30 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%index_8,), kwargs = {})
#   %ne_8 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_30, inf), kwargs = {})
#   %mul_343 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_15, %ne_8), kwargs = {})
#   %ge_8 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%index_8, 0), kwargs = {})
#   %bitwise_and_30 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%mul_343, %ge_8), kwargs = {})
#   %lt_6 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%index_8, 1), kwargs = {})
#   %bitwise_and_31 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_30, %lt_6), kwargs = {})
#   %eq_16 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%view_8, %view_8), kwargs = {})
#   %abs_31 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%view_8,), kwargs = {})
#   %ne_9 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_31, inf), kwargs = {})
#   %mul_344 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_16, %ne_9), kwargs = {})
#   %logical_not_12 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_344,), kwargs = {})
#   %any_7 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_12, 0), kwargs = {})
#   %logical_not_13 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_7,), kwargs = {})
#   %bitwise_and_32 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_31, %logical_not_13), kwargs = {})
#   %sub_33 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_9, %view_8), kwargs = {})
#   %pow_15 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_33, 2), kwargs = {})
#   %sum_9 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_15, [0]), kwargs = {})
#   %pow_16 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_9, 0.5), kwargs = {})
#   %sub_36 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_10, %view_8), kwargs = {})
#   %pow_17 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_36, 2), kwargs = {})
#   %sum_10 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_17, [0]), kwargs = {})
#   %pow_18 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_10, 0.5), kwargs = {})
#   %maximum_2 : [num_users=3] = call_function[target=torch.ops.aten.maximum.default](args = (%pow_16, %pow_18), kwargs = {})
#   %eq_17 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%maximum_2, %maximum_2), kwargs = {})
#   %abs_32 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%maximum_2,), kwargs = {})
#   %ne_10 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_32, inf), kwargs = {})
#   %mul_345 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_17, %ne_10), kwargs = {})
#   %bitwise_and_33 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_32, %mul_345), kwargs = {})
#   %gt_24 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%maximum_2, 1e-10), kwargs = {})
#   %bitwise_and_34 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_33, %gt_24), kwargs = {})
#   %bitwise_and_37 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_36, %bitwise_and_34), kwargs = {})
#   %index_12 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_638, [None, %clamp_max_6, %clamp_max_5]), kwargs = {})
#   %index_13 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_639, [None, %arg1_1, %arg2_1]), kwargs = {})
#   %eq_18 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_12, %index_13), kwargs = {})
#   %logical_not_14 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%eq_18,), kwargs = {})
#   %any_8 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_14, 0), kwargs = {})
#   %logical_not_15 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_8,), kwargs = {})
#   %bitwise_and_38 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_37, %logical_not_15), kwargs = {})
#   %gt_25 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%pow_6, 1e-08), kwargs = {})
#   %bitwise_and_39 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_38, %gt_25), kwargs = {})
#   %index_9 : [num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_633, [None, %clamp_max_6, %clamp_max_5]), kwargs = {})
#   %pow_19 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%index_9, 2), kwargs = {})
#   %sum_11 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_19, [0]), kwargs = {})
#   %pow_20 : [num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_11, 0.5), kwargs = {})
#   %gt_26 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%pow_20, 1e-08), kwargs = {})
#   %bitwise_and_40 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_39, %gt_26), kwargs = {})
#   %clamp_min_10 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%pow_20, 1e-12), kwargs = {})
#   %div_87 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%index_9, %clamp_min_10), kwargs = {})
#   %mul_346 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_28, %div_87), kwargs = {})
#   %sum_12 : [num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_346, [0]), kwargs = {})
#   %ge_9 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%sum_12, 0.95), kwargs = {})
#   %bitwise_and_41 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_40, %ge_9), kwargs = {})
#   %le_4 : [num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_33, 0.1), kwargs = {})
#   %bitwise_and_42 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_41, %le_4), kwargs = {})
#   %convert_element_type_23 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_8, torch.float32), kwargs = {})
#   %sub_38 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type_23, %convert_element_type_5), kwargs = {})
#   %pow_21 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_38, 2), kwargs = {})
#   %sum_13 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_21, [0]), kwargs = {})
#   %pow_22 : [num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_13, 0.5), kwargs = {})
#   %le_5 : [num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%pow_22, %clamp_min_1), kwargs = {})
#   %bitwise_and_43 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_42, %le_5), kwargs = {})
#   %sub_39 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sum_12, 0.95), kwargs = {})
#   %div_88 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_39, 0.05), kwargs = {})
#   %clamp_min_11 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_88, 0), kwargs = {})
#   %clamp_max_7 : [num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_11, 1), kwargs = {})
#   %div_89 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%abs_33, 0.1), kwargs = {})
#   %sub_40 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %div_89), kwargs = {})
#   %clamp_min_12 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_40, 0), kwargs = {})
#   %clamp_max_8 : [num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_12, 1), kwargs = {})
#   %mul_347 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_max_7, %clamp_max_8), kwargs = {})
#   %neg_1 : [num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%pow_22,), kwargs = {})
#   %div_90 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg_1, %clamp_min_1), kwargs = {})
#   %exp_1 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%div_90,), kwargs = {})
#   %mul_348 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_347, %exp_1), kwargs = {})
#   %full_default_43 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_32 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_43, %mul_348, %full_default_43), kwargs = {})
#   %index_14 : [num_users=7] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_641, [%clamp_max_11, %clamp_max_10]), kwargs = {})
#   %eq_21 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_14, %index_14), kwargs = {})
#   %abs_40 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%index_14,), kwargs = {})
#   %ne_11 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_40, inf), kwargs = {})
#   %mul_452 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_21, %ne_11), kwargs = {})
#   %ge_12 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%index_14, 0), kwargs = {})
#   %bitwise_and_47 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%mul_452, %ge_12), kwargs = {})
#   %lt_9 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%index_14, 1), kwargs = {})
#   %bitwise_and_48 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_47, %lt_9), kwargs = {})
#   %eq_22 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%view_11, %view_11), kwargs = {})
#   %abs_41 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%view_11,), kwargs = {})
#   %ne_12 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_41, inf), kwargs = {})
#   %mul_453 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_22, %ne_12), kwargs = {})
#   %logical_not_16 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_453,), kwargs = {})
#   %any_9 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_16, 0), kwargs = {})
#   %logical_not_17 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_9,), kwargs = {})
#   %bitwise_and_49 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_48, %logical_not_17), kwargs = {})
#   %sub_45 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_12, %view_11), kwargs = {})
#   %pow_23 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_45, 2), kwargs = {})
#   %sum_14 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_23, [0]), kwargs = {})
#   %pow_24 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_14, 0.5), kwargs = {})
#   %sub_48 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_13, %view_11), kwargs = {})
#   %pow_25 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_48, 2), kwargs = {})
#   %sum_15 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_25, [0]), kwargs = {})
#   %pow_26 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_15, 0.5), kwargs = {})
#   %maximum_3 : [num_users=3] = call_function[target=torch.ops.aten.maximum.default](args = (%pow_24, %pow_26), kwargs = {})
#   %eq_23 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%maximum_3, %maximum_3), kwargs = {})
#   %abs_42 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%maximum_3,), kwargs = {})
#   %ne_13 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_42, inf), kwargs = {})
#   %mul_454 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_23, %ne_13), kwargs = {})
#   %bitwise_and_50 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_49, %mul_454), kwargs = {})
#   %gt_33 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%maximum_3, 1e-10), kwargs = {})
#   %bitwise_and_51 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_50, %gt_33), kwargs = {})
#   %bitwise_and_54 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_53, %bitwise_and_51), kwargs = {})
#   %index_18 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_841, [None, %clamp_max_11, %clamp_max_10]), kwargs = {})
#   %index_19 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_842, [None, %arg1_1, %arg2_1]), kwargs = {})
#   %eq_24 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_18, %index_19), kwargs = {})
#   %logical_not_18 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%eq_24,), kwargs = {})
#   %any_10 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_18, 0), kwargs = {})
#   %logical_not_19 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_10,), kwargs = {})
#   %bitwise_and_55 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_54, %logical_not_19), kwargs = {})
#   %gt_34 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%pow_6, 1e-08), kwargs = {})
#   %bitwise_and_56 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_55, %gt_34), kwargs = {})
#   %index_15 : [num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_836, [None, %clamp_max_11, %clamp_max_10]), kwargs = {})
#   %pow_27 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%index_15, 2), kwargs = {})
#   %sum_16 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_27, [0]), kwargs = {})
#   %pow_28 : [num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_16, 0.5), kwargs = {})
#   %gt_35 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%pow_28, 1e-08), kwargs = {})
#   %bitwise_and_57 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_56, %gt_35), kwargs = {})
#   %clamp_min_16 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%pow_28, 1e-12), kwargs = {})
#   %div_118 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%index_15, %clamp_min_16), kwargs = {})
#   %mul_455 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_28, %div_118), kwargs = {})
#   %sum_17 : [num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_455, [0]), kwargs = {})
#   %ge_13 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%sum_17, 0.95), kwargs = {})
#   %bitwise_and_58 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_57, %ge_13), kwargs = {})
#   %index_16 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_838, [%clamp_max_11, %clamp_max_10]), kwargs = {})
#   %index_17 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_840, [%arg1_1, %arg2_1]), kwargs = {})
#   %sub_49 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_16, %index_17), kwargs = {})
#   %abs_43 : [num_users=2] = call_function[target=torch.ops.aten.abs.default](args = (%sub_49,), kwargs = {})
#   %le_6 : [num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_43, 0.1), kwargs = {})
#   %bitwise_and_59 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_58, %le_6), kwargs = {})
#   %convert_element_type_31 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_11, torch.float32), kwargs = {})
#   %sub_50 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type_31, %convert_element_type_5), kwargs = {})
#   %pow_29 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_50, 2), kwargs = {})
#   %sum_18 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_29, [0]), kwargs = {})
#   %pow_30 : [num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_18, 0.5), kwargs = {})
#   %le_7 : [num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%pow_30, %clamp_min_1), kwargs = {})
#   %bitwise_and_60 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_59, %le_7), kwargs = {})
#   %sub_51 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sum_17, 0.95), kwargs = {})
#   %div_119 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_51, 0.05), kwargs = {})
#   %clamp_min_17 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_119, 0), kwargs = {})
#   %clamp_max_12 : [num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_17, 1), kwargs = {})
#   %div_120 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%abs_43, 0.1), kwargs = {})
#   %sub_52 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %div_120), kwargs = {})
#   %clamp_min_18 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_52, 0), kwargs = {})
#   %clamp_max_13 : [num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_18, 1), kwargs = {})
#   %mul_456 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_max_12, %clamp_max_13), kwargs = {})
#   %neg_2 : [num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%pow_30,), kwargs = {})
#   %div_121 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg_2, %clamp_min_1), kwargs = {})
#   %exp_2 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%div_121,), kwargs = {})
#   %mul_457 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_456, %exp_2), kwargs = {})
#   %full_default_56 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_42 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_60, %mul_457, %full_default_56), kwargs = {})
#   %index_20 : [num_users=7] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_844, [%clamp_max_16, %clamp_max_15]), kwargs = {})
#   %eq_27 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_20, %index_20), kwargs = {})
#   %abs_50 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%index_20,), kwargs = {})
#   %ne_14 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_50, inf), kwargs = {})
#   %mul_561 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_27, %ne_14), kwargs = {})
#   %ge_16 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%index_20, 0), kwargs = {})
#   %bitwise_and_64 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%mul_561, %ge_16), kwargs = {})
#   %lt_12 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%index_20, 1), kwargs = {})
#   %bitwise_and_65 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_64, %lt_12), kwargs = {})
#   %eq_28 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%view_14, %view_14), kwargs = {})
#   %abs_51 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%view_14,), kwargs = {})
#   %ne_15 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_51, inf), kwargs = {})
#   %mul_562 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_28, %ne_15), kwargs = {})
#   %logical_not_20 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_562,), kwargs = {})
#   %any_11 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_20, 0), kwargs = {})
#   %logical_not_21 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_11,), kwargs = {})
#   %bitwise_and_66 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_65, %logical_not_21), kwargs = {})
#   %sub_57 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_15, %view_14), kwargs = {})
#   %pow_31 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_57, 2), kwargs = {})
#   %sum_19 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_31, [0]), kwargs = {})
#   %pow_32 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_19, 0.5), kwargs = {})
#   %sub_60 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_16, %view_14), kwargs = {})
#   %pow_33 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_60, 2), kwargs = {})
#   %sum_20 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_33, [0]), kwargs = {})
#   %pow_34 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_20, 0.5), kwargs = {})
#   %maximum_4 : [num_users=3] = call_function[target=torch.ops.aten.maximum.default](args = (%pow_32, %pow_34), kwargs = {})
#   %eq_29 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%maximum_4, %maximum_4), kwargs = {})
#   %abs_52 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%maximum_4,), kwargs = {})
#   %ne_16 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_52, inf), kwargs = {})
#   %mul_563 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_29, %ne_16), kwargs = {})
#   %bitwise_and_67 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_66, %mul_563), kwargs = {})
#   %gt_42 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%maximum_4, 1e-10), kwargs = {})
#   %bitwise_and_68 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_67, %gt_42), kwargs = {})
#   %bitwise_and_71 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_70, %bitwise_and_68), kwargs = {})
#   %index_24 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1044, [None, %clamp_max_16, %clamp_max_15]), kwargs = {})
#   %index_25 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1045, [None, %arg1_1, %arg2_1]), kwargs = {})
#   %eq_30 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_24, %index_25), kwargs = {})
#   %logical_not_22 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%eq_30,), kwargs = {})
#   %any_12 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_22, 0), kwargs = {})
#   %logical_not_23 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_12,), kwargs = {})
#   %bitwise_and_72 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_71, %logical_not_23), kwargs = {})
#   %gt_43 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%pow_6, 1e-08), kwargs = {})
#   %bitwise_and_73 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_72, %gt_43), kwargs = {})
#   %index_21 : [num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1039, [None, %clamp_max_16, %clamp_max_15]), kwargs = {})
#   %pow_35 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%index_21, 2), kwargs = {})
#   %sum_21 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_35, [0]), kwargs = {})
#   %pow_36 : [num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_21, 0.5), kwargs = {})
#   %gt_44 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%pow_36, 1e-08), kwargs = {})
#   %bitwise_and_74 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_73, %gt_44), kwargs = {})
#   %clamp_min_22 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%pow_36, 1e-12), kwargs = {})
#   %div_149 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%index_21, %clamp_min_22), kwargs = {})
#   %mul_564 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_28, %div_149), kwargs = {})
#   %sum_22 : [num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_564, [0]), kwargs = {})
#   %ge_17 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%sum_22, 0.95), kwargs = {})
#   %bitwise_and_75 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_74, %ge_17), kwargs = {})
#   %index_22 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1041, [%clamp_max_16, %clamp_max_15]), kwargs = {})
#   %index_23 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1043, [%arg1_1, %arg2_1]), kwargs = {})
#   %sub_61 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_22, %index_23), kwargs = {})
#   %abs_53 : [num_users=2] = call_function[target=torch.ops.aten.abs.default](args = (%sub_61,), kwargs = {})
#   %le_8 : [num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_53, 0.1), kwargs = {})
#   %bitwise_and_76 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_75, %le_8), kwargs = {})
#   %convert_element_type_39 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_14, torch.float32), kwargs = {})
#   %sub_62 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type_39, %convert_element_type_5), kwargs = {})
#   %pow_37 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_62, 2), kwargs = {})
#   %sum_23 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_37, [0]), kwargs = {})
#   %pow_38 : [num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_23, 0.5), kwargs = {})
#   %le_9 : [num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%pow_38, %clamp_min_1), kwargs = {})
#   %bitwise_and_77 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_76, %le_9), kwargs = {})
#   %sub_63 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sum_22, 0.95), kwargs = {})
#   %div_150 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_63, 0.05), kwargs = {})
#   %clamp_min_23 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_150, 0), kwargs = {})
#   %clamp_max_17 : [num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_23, 1), kwargs = {})
#   %div_151 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%abs_53, 0.1), kwargs = {})
#   %sub_64 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %div_151), kwargs = {})
#   %clamp_min_24 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_64, 0), kwargs = {})
#   %clamp_max_18 : [num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_24, 1), kwargs = {})
#   %mul_565 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_max_17, %clamp_max_18), kwargs = {})
#   %neg_3 : [num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%pow_38,), kwargs = {})
#   %div_152 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg_3, %clamp_min_1), kwargs = {})
#   %exp_3 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%div_152,), kwargs = {})
#   %mul_566 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_565, %exp_3), kwargs = {})
#   %full_default_69 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_52 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_77, %mul_566, %full_default_69), kwargs = {})
#   %mul_673 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1244, %getitem_3), kwargs = {})
#   %mul_674 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1246, %getitem_4), kwargs = {})
#   %add_484 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_673, %mul_674), kwargs = {})
#   %mul_675 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1248, %getitem_5), kwargs = {})
#   %add_485 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_484, %mul_675), kwargs = {})
#   %full_default_79 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_676 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1250, %full_default_79), kwargs = {})
#   %add_486 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_485, %mul_676), kwargs = {})
#   %mul_677 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1252, %getitem_3), kwargs = {})
#   %mul_678 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1254, %getitem_4), kwargs = {})
#   %add_487 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_677, %mul_678), kwargs = {})
#   %mul_679 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1256, %getitem_5), kwargs = {})
#   %add_488 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_487, %mul_679), kwargs = {})
#   %mul_680 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1258, %full_default_79), kwargs = {})
#   %add_489 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_488, %mul_680), kwargs = {})
#   %mul_681 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1260, %getitem_3), kwargs = {})
#   %mul_682 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1262, %getitem_4), kwargs = {})
#   %add_490 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_681, %mul_682), kwargs = {})
#   %mul_683 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1264, %getitem_5), kwargs = {})
#   %add_491 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_490, %mul_683), kwargs = {})
#   %mul_684 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1266, %full_default_79), kwargs = {})
#   %add_492 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_491, %mul_684), kwargs = {})
#   %mul_685 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1268, %getitem_3), kwargs = {})
#   %mul_686 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1270, %getitem_4), kwargs = {})
#   %add_493 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_685, %mul_686), kwargs = {})
#   %mul_687 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1272, %getitem_5), kwargs = {})
#   %add_494 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_493, %mul_687), kwargs = {})
#   %mul_688 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1274, %full_default_79), kwargs = {})
#   %add_495 : [num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_494, %mul_688), kwargs = {})
#   %eq_33 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_26, %index_26), kwargs = {})
#   %abs_60 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%index_26,), kwargs = {})
#   %ne_17 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_60, inf), kwargs = {})
#   %mul_670 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_33, %ne_17), kwargs = {})
#   %ge_18 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%index_26, 0), kwargs = {})
#   %bitwise_and_78 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%mul_670, %ge_18), kwargs = {})
#   %lt_13 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%index_26, 1), kwargs = {})
#   %bitwise_and_79 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_78, %lt_13), kwargs = {})
#   %eq_34 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%view_17, %view_17), kwargs = {})
#   %abs_61 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%view_17,), kwargs = {})
#   %ne_18 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_61, inf), kwargs = {})
#   %mul_671 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_34, %ne_18), kwargs = {})
#   %logical_not_24 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_671,), kwargs = {})
#   %any_13 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_24, 0), kwargs = {})
#   %logical_not_25 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_13,), kwargs = {})
#   %bitwise_and_80 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_79, %logical_not_25), kwargs = {})
#   %add_434 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_408, 1), kwargs = {})
#   %div_162 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_434, 1680), kwargs = {})
#   %mul_602 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_162, 2), kwargs = {})
#   %sub_67 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_602, 1), kwargs = {})
#   %mul_604 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1115, %sub_67), kwargs = {})
#   %div_163 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_409, 1760), kwargs = {})
#   %mul_603 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_163, 2), kwargs = {})
#   %sub_68 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_603), kwargs = {})
#   %mul_605 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1117, %sub_68), kwargs = {})
#   %add_435 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_604, %mul_605), kwargs = {})
#   %convert_element_type_45 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_26, torch.float64), kwargs = {})
#   %mul_606 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1119, %convert_element_type_45), kwargs = {})
#   %add_436 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_435, %mul_606), kwargs = {})
#   %full_default_73 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_607 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1121, %full_default_73), kwargs = {})
#   %add_437 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_436, %mul_607), kwargs = {})
#   %mul_616 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1139, %sub_67), kwargs = {})
#   %mul_617 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1141, %sub_68), kwargs = {})
#   %add_444 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_616, %mul_617), kwargs = {})
#   %mul_618 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1143, %convert_element_type_45), kwargs = {})
#   %add_445 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_444, %mul_618), kwargs = {})
#   %mul_619 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1145, %full_default_73), kwargs = {})
#   %add_446 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_445, %mul_619), kwargs = {})
#   %abs_56 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_446,), kwargs = {})
#   %gt_47 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_56, 1e-12), kwargs = {})
#   %full_default_74 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_55 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_47, %add_446, %full_default_74), kwargs = {})
#   %div_164 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_437, %where_55), kwargs = {})
#   %mul_620 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1147, %div_164), kwargs = {})
#   %mul_608 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1123, %sub_67), kwargs = {})
#   %mul_609 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1125, %sub_68), kwargs = {})
#   %add_438 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_608, %mul_609), kwargs = {})
#   %mul_610 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1127, %convert_element_type_45), kwargs = {})
#   %add_439 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_438, %mul_610), kwargs = {})
#   %mul_611 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1129, %full_default_73), kwargs = {})
#   %add_440 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_439, %mul_611), kwargs = {})
#   %div_165 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_440, %where_55), kwargs = {})
#   %mul_621 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1149, %div_165), kwargs = {})
#   %add_447 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_620, %mul_621), kwargs = {})
#   %mul_612 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1131, %sub_67), kwargs = {})
#   %mul_613 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1133, %sub_68), kwargs = {})
#   %add_441 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_612, %mul_613), kwargs = {})
#   %mul_614 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1135, %convert_element_type_45), kwargs = {})
#   %add_442 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_441, %mul_614), kwargs = {})
#   %mul_615 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1137, %full_default_73), kwargs = {})
#   %add_443 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_442, %mul_615), kwargs = {})
#   %div_166 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_443, %where_55), kwargs = {})
#   %mul_622 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1151, %div_166), kwargs = {})
#   %add_448 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_447, %mul_622), kwargs = {})
#   %div_167 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_446, %where_55), kwargs = {})
#   %mul_623 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1153, %div_167), kwargs = {})
#   %add_449 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_448, %mul_623), kwargs = {})
#   %mul_632 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1171, %div_164), kwargs = {})
#   %mul_633 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1173, %div_165), kwargs = {})
#   %add_456 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_632, %mul_633), kwargs = {})
#   %mul_634 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1175, %div_166), kwargs = {})
#   %add_457 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_456, %mul_634), kwargs = {})
#   %mul_635 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1177, %div_167), kwargs = {})
#   %add_458 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_457, %mul_635), kwargs = {})
#   %abs_57 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_458,), kwargs = {})
#   %gt_48 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_57, 1e-12), kwargs = {})
#   %full_default_75 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_56 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_48, %add_458, %full_default_75), kwargs = {})
#   %div_168 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_449, %where_56), kwargs = {})
#   %mul_624 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1155, %div_164), kwargs = {})
#   %mul_625 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1157, %div_165), kwargs = {})
#   %add_450 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_624, %mul_625), kwargs = {})
#   %mul_626 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1159, %div_166), kwargs = {})
#   %add_451 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_450, %mul_626), kwargs = {})
#   %mul_627 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1161, %div_167), kwargs = {})
#   %add_452 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_451, %mul_627), kwargs = {})
#   %div_169 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_452, %where_56), kwargs = {})
#   %mul_628 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1163, %div_164), kwargs = {})
#   %mul_629 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1165, %div_165), kwargs = {})
#   %add_453 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_628, %mul_629), kwargs = {})
#   %mul_630 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1167, %div_166), kwargs = {})
#   %add_454 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_453, %mul_630), kwargs = {})
#   %mul_631 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1169, %div_167), kwargs = {})
#   %add_455 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_454, %mul_631), kwargs = {})
#   %div_170 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_455, %where_56), kwargs = {})
#   %div_171 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_408, 1680), kwargs = {})
#   %mul_636 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_171, 2), kwargs = {})
#   %sub_70 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_636, 1), kwargs = {})
#   %mul_638 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1179, %sub_70), kwargs = {})
#   %add_459 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_409, 1), kwargs = {})
#   %div_172 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_459, 1760), kwargs = {})
#   %mul_637 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_172, 2), kwargs = {})
#   %sub_71 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_637), kwargs = {})
#   %mul_639 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1181, %sub_71), kwargs = {})
#   %add_460 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_638, %mul_639), kwargs = {})
#   %convert_element_type_46 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_26, torch.float64), kwargs = {})
#   %mul_640 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1183, %convert_element_type_46), kwargs = {})
#   %add_461 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_460, %mul_640), kwargs = {})
#   %full_default_76 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_641 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1185, %full_default_76), kwargs = {})
#   %add_462 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_461, %mul_641), kwargs = {})
#   %mul_650 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1203, %sub_70), kwargs = {})
#   %mul_651 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1205, %sub_71), kwargs = {})
#   %add_469 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_650, %mul_651), kwargs = {})
#   %mul_652 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1207, %convert_element_type_46), kwargs = {})
#   %add_470 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_469, %mul_652), kwargs = {})
#   %mul_653 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1209, %full_default_76), kwargs = {})
#   %add_471 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_470, %mul_653), kwargs = {})
#   %abs_58 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_471,), kwargs = {})
#   %gt_49 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_58, 1e-12), kwargs = {})
#   %full_default_77 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_57 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_49, %add_471, %full_default_77), kwargs = {})
#   %div_173 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_462, %where_57), kwargs = {})
#   %mul_654 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1211, %div_173), kwargs = {})
#   %mul_642 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1187, %sub_70), kwargs = {})
#   %mul_643 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1189, %sub_71), kwargs = {})
#   %add_463 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_642, %mul_643), kwargs = {})
#   %mul_644 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1191, %convert_element_type_46), kwargs = {})
#   %add_464 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_463, %mul_644), kwargs = {})
#   %mul_645 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1193, %full_default_76), kwargs = {})
#   %add_465 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_464, %mul_645), kwargs = {})
#   %div_174 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_465, %where_57), kwargs = {})
#   %mul_655 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1213, %div_174), kwargs = {})
#   %add_472 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_654, %mul_655), kwargs = {})
#   %mul_646 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1195, %sub_70), kwargs = {})
#   %mul_647 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1197, %sub_71), kwargs = {})
#   %add_466 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_646, %mul_647), kwargs = {})
#   %mul_648 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1199, %convert_element_type_46), kwargs = {})
#   %add_467 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_466, %mul_648), kwargs = {})
#   %mul_649 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1201, %full_default_76), kwargs = {})
#   %add_468 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_467, %mul_649), kwargs = {})
#   %div_175 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_468, %where_57), kwargs = {})
#   %mul_656 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1215, %div_175), kwargs = {})
#   %add_473 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_472, %mul_656), kwargs = {})
#   %div_176 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_471, %where_57), kwargs = {})
#   %mul_657 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1217, %div_176), kwargs = {})
#   %add_474 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_473, %mul_657), kwargs = {})
#   %mul_666 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1235, %div_173), kwargs = {})
#   %mul_667 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1237, %div_174), kwargs = {})
#   %add_481 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_666, %mul_667), kwargs = {})
#   %mul_668 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1239, %div_175), kwargs = {})
#   %add_482 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_481, %mul_668), kwargs = {})
#   %mul_669 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1241, %div_176), kwargs = {})
#   %add_483 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_482, %mul_669), kwargs = {})
#   %abs_59 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_483,), kwargs = {})
#   %gt_50 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_59, 1e-12), kwargs = {})
#   %full_default_78 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_58 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_50, %add_483, %full_default_78), kwargs = {})
#   %div_177 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_474, %where_58), kwargs = {})
#   %mul_658 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1219, %div_173), kwargs = {})
#   %mul_659 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1221, %div_174), kwargs = {})
#   %add_475 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_658, %mul_659), kwargs = {})
#   %mul_660 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1223, %div_175), kwargs = {})
#   %add_476 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_475, %mul_660), kwargs = {})
#   %mul_661 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1225, %div_176), kwargs = {})
#   %add_477 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_476, %mul_661), kwargs = {})
#   %div_178 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_477, %where_58), kwargs = {})
#   %mul_662 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1227, %div_173), kwargs = {})
#   %mul_663 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1229, %div_174), kwargs = {})
#   %add_478 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_662, %mul_663), kwargs = {})
#   %mul_664 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1231, %div_175), kwargs = {})
#   %add_479 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_478, %mul_664), kwargs = {})
#   %mul_665 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1233, %div_176), kwargs = {})
#   %add_480 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_479, %mul_665), kwargs = {})
#   %div_179 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_480, %where_58), kwargs = {})
triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_clamp_min_div_eq_exp_ge_gt_index_le_linalg_vector_norm_lt_maximum_mul_ne_neg_ones_like_rsub_scalar_tensor_sub_sum_where_8 = async_compile.triton('triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_clamp_min_div_eq_exp_ge_gt_index_le_linalg_vector_norm_lt_maximum_mul_ne_neg_ones_like_rsub_scalar_tensor_sub_sum_where_8', '''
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
''', device_str='cuda')


# kernel path: /data2/syq/stereo-oidn-seven-comparison-20261022/inductor/3i/c3ip3ccpctn73h57hcw7ckg67hdr23we6dmufbozsu6sib2nsujp.py
# Topologically Sorted Source Nodes: [mul_669, add_496, px_1, nan_to_num_6, sub_74, floor_2, bx_1, mul_671, add_497, sub_73, py_1, nan_to_num_7, sub_75, floor_3, by_1, all_14, gt_53, and__83, abs_44, le_10, all_15, and__84, ix_4, ge_20, lt_14, and__88, iy_4, ge_21, lt_15, sy_4, sx_4, getitem_666, double_32, x_6, truediv_182, mul_678, sub_82, mul_680, double_33, y_6, truediv_183, mul_679, sub_83, mul_681, add_504, double_34, mul_682, add_505, ones_like_20, mul_683, t_126, mul_692, mul_693, add_513, mul_694, add_514, mul_695, t_129, abs_45, gt_54, where_42, truediv_184, mul_696, mul_684, mul_685, add_507, mul_686, add_508, mul_687, t_127, truediv_185, mul_697, add_516, mul_688, mul_689, add_510, mul_690, add_511, mul_691, t_128, truediv_186, mul_698, add_517, truediv_187, mul_699, t_130, mul_708, mul_709, add_525, mul_710, add_526, mul_711, add_527, abs_46, gt_55, where_43, truediv_188, mul_700, mul_701, add_519, mul_702, add_520, mul_703, t_131, truediv_189, mul_704, mul_705, add_522, mul_706, add_523, mul_707, t_132, truediv_190, add_528, truediv_191, mul_712, sub_84, mul_714, truediv_192, mul_713, sub_85, mul_715, add_529, double_35, mul_716, add_530, ones_like_21, mul_717, t_133, mul_726, mul_727, add_538, mul_728, add_539, mul_729, t_136, abs_47, gt_56, where_44, truediv_193, mul_730, mul_718, mul_719, add_532, mul_720, add_533, mul_721, t_134, truediv_194, mul_731, add_541, mul_722, mul_723, add_535, mul_724, add_536, mul_725, t_135, truediv_195, mul_732, add_542, truediv_196, mul_733, t_137, mul_742, mul_743, add_550, mul_744, add_551, mul_745, add_552, abs_48, gt_57, where_45, truediv_197, mul_734, mul_735, add_544, mul_736, add_545, mul_737, t_138, truediv_198, mul_738, mul_739, add_547, mul_740, add_548, mul_741, t_139, truediv_199, truediv_200, mul_746, sub_87, mul_748, add_553, truediv_201, mul_747, sub_88, mul_749, add_554, double_36, mul_750, add_555, ones_like_22, mul_751, t_140, mul_760, mul_761, add_563, mul_762, add_564, mul_763, t_143, abs_49, gt_58, where_46, truediv_202, mul_764, mul_752, mul_753, add_557, mul_754, add_558, mul_755, t_141, truediv_203, mul_765, add_566, mul_756, mul_757, add_560, mul_758, add_561, mul_759, t_142, truediv_204, mul_766, add_567, truediv_205, mul_767, t_144, mul_776, mul_777, add_575, mul_778, add_576, mul_779, add_577, abs_50, gt_59, where_47, truediv_206, mul_768, mul_769, add_569, mul_770, add_570, mul_771, t_145, truediv_207, mul_772, mul_773, add_572, mul_774, add_573, mul_775, t_146, truediv_208], Original ATen: [aten.mul, aten.add, aten.nan_to_num, aten.sub, aten.floor, aten._to_copy, aten.rsub, aten.all, aten.gt, aten.bitwise_and, aten.abs, aten.le, aten.ge, aten.lt, aten.clamp, aten.index, aten.div, aten.ones_like, aten.scalar_tensor, aten.where]
# Source node to ATen node mapping:
#   abs_44 => abs_65
#   abs_45 => abs_67
#   abs_46 => abs_68
#   abs_47 => abs_69
#   abs_48 => abs_70
#   abs_49 => abs_71
#   abs_50 => abs_72
#   add_496 => add_496
#   add_497 => add_497
#   add_504 => add_504
#   add_505 => add_505
#   add_507 => add_507
#   add_508 => add_508
#   add_510 => add_510
#   add_511 => add_511
#   add_513 => add_513
#   add_514 => add_514
#   add_516 => add_516
#   add_517 => add_517
#   add_519 => add_519
#   add_520 => add_520
#   add_522 => add_522
#   add_523 => add_523
#   add_525 => add_525
#   add_526 => add_526
#   add_527 => add_527
#   add_528 => add_528
#   add_529 => add_529
#   add_530 => add_530
#   add_532 => add_532
#   add_533 => add_533
#   add_535 => add_535
#   add_536 => add_536
#   add_538 => add_538
#   add_539 => add_539
#   add_541 => add_541
#   add_542 => add_542
#   add_544 => add_544
#   add_545 => add_545
#   add_547 => add_547
#   add_548 => add_548
#   add_550 => add_550
#   add_551 => add_551
#   add_552 => add_552
#   add_553 => add_553
#   add_554 => add_554
#   add_555 => add_555
#   add_557 => add_557
#   add_558 => add_558
#   add_560 => add_560
#   add_561 => add_561
#   add_563 => add_563
#   add_564 => add_564
#   add_566 => add_566
#   add_567 => add_567
#   add_569 => add_569
#   add_570 => add_570
#   add_572 => add_572
#   add_573 => add_573
#   add_575 => add_575
#   add_576 => add_576
#   add_577 => add_577
#   all_14 => any_14, logical_not_26, logical_not_27
#   all_15 => any_15, logical_not_28, logical_not_29
#   and__83 => bitwise_and_83
#   and__84 => bitwise_and_84
#   and__88 => bitwise_and_88
#   bx_1 => convert_element_type_50
#   by_1 => convert_element_type_51
#   double_32 => convert_element_type_52
#   double_33 => convert_element_type_53
#   double_34 => convert_element_type_54
#   double_35 => convert_element_type_55
#   double_36 => convert_element_type_56
#   floor_2 => floor_2
#   floor_3 => floor_3
#   ge_20 => ge_20
#   ge_21 => ge_21
#   getitem_666 => index_28
#   gt_53 => gt_53
#   gt_54 => gt_54
#   gt_55 => gt_55
#   gt_56 => gt_56
#   gt_57 => gt_57
#   gt_58 => gt_58
#   gt_59 => gt_59
#   ix_4 => add_500
#   iy_4 => add_501
#   le_10 => le_10
#   lt_14 => lt_14
#   lt_15 => lt_15
#   mul_669 => mul_691
#   mul_671 => mul_693
#   mul_678 => mul_700
#   mul_679 => mul_701
#   mul_680 => mul_702
#   mul_681 => mul_703
#   mul_682 => mul_704
#   mul_683 => mul_705
#   mul_684 => mul_706
#   mul_685 => mul_707
#   mul_686 => mul_708
#   mul_687 => mul_709
#   mul_688 => mul_710
#   mul_689 => mul_711
#   mul_690 => mul_712
#   mul_691 => mul_713
#   mul_692 => mul_714
#   mul_693 => mul_715
#   mul_694 => mul_716
#   mul_695 => mul_717
#   mul_696 => mul_718
#   mul_697 => mul_719
#   mul_698 => mul_720
#   mul_699 => mul_721
#   mul_700 => mul_722
#   mul_701 => mul_723
#   mul_702 => mul_724
#   mul_703 => mul_725
#   mul_704 => mul_726
#   mul_705 => mul_727
#   mul_706 => mul_728
#   mul_707 => mul_729
#   mul_708 => mul_730
#   mul_709 => mul_731
#   mul_710 => mul_732
#   mul_711 => mul_733
#   mul_712 => mul_734
#   mul_713 => mul_735
#   mul_714 => mul_736
#   mul_715 => mul_737
#   mul_716 => mul_738
#   mul_717 => mul_739
#   mul_718 => mul_740
#   mul_719 => mul_741
#   mul_720 => mul_742
#   mul_721 => mul_743
#   mul_722 => mul_744
#   mul_723 => mul_745
#   mul_724 => mul_746
#   mul_725 => mul_747
#   mul_726 => mul_748
#   mul_727 => mul_749
#   mul_728 => mul_750
#   mul_729 => mul_751
#   mul_730 => mul_752
#   mul_731 => mul_753
#   mul_732 => mul_754
#   mul_733 => mul_755
#   mul_734 => mul_756
#   mul_735 => mul_757
#   mul_736 => mul_758
#   mul_737 => mul_759
#   mul_738 => mul_760
#   mul_739 => mul_761
#   mul_740 => mul_762
#   mul_741 => mul_763
#   mul_742 => mul_764
#   mul_743 => mul_765
#   mul_744 => mul_766
#   mul_745 => mul_767
#   mul_746 => mul_768
#   mul_747 => mul_769
#   mul_748 => mul_770
#   mul_749 => mul_771
#   mul_750 => mul_772
#   mul_751 => mul_773
#   mul_752 => mul_774
#   mul_753 => mul_775
#   mul_754 => mul_776
#   mul_755 => mul_777
#   mul_756 => mul_778
#   mul_757 => mul_779
#   mul_758 => mul_780
#   mul_759 => mul_781
#   mul_760 => mul_782
#   mul_761 => mul_783
#   mul_762 => mul_784
#   mul_763 => mul_785
#   mul_764 => mul_786
#   mul_765 => mul_787
#   mul_766 => mul_788
#   mul_767 => mul_789
#   mul_768 => mul_790
#   mul_769 => mul_791
#   mul_770 => mul_792
#   mul_771 => mul_793
#   mul_772 => mul_794
#   mul_773 => mul_795
#   mul_774 => mul_796
#   mul_775 => mul_797
#   mul_776 => mul_798
#   mul_777 => mul_799
#   mul_778 => mul_800
#   mul_779 => mul_801
#   nan_to_num_6 => eq_38, eq_39, full_default_81, full_default_82, full_default_83, isnan_6, where_60, where_61, where_62
#   nan_to_num_7 => eq_40, eq_41, full_default_84, full_default_85, full_default_86, isnan_7, where_63, where_64, where_65
#   ones_like_20 => full_default_88
#   ones_like_21 => full_default_91
#   ones_like_22 => full_default_94
#   px_1 => mul_692
#   py_1 => mul_694
#   sub_73 => sub_73
#   sub_74 => sub_74
#   sub_75 => sub_75
#   sub_82 => sub_82
#   sub_83 => sub_83
#   sub_84 => sub_84
#   sub_85 => sub_85
#   sub_87 => sub_87
#   sub_88 => sub_88
#   sx_4 => clamp_max_20, clamp_min_28
#   sy_4 => clamp_max_21, clamp_min_29
#   t_126 => add_506
#   t_127 => add_509
#   t_128 => add_512
#   t_129 => add_515
#   t_130 => add_518
#   t_131 => add_521
#   t_132 => add_524
#   t_133 => add_531
#   t_134 => add_534
#   t_135 => add_537
#   t_136 => add_540
#   t_137 => add_543
#   t_138 => add_546
#   t_139 => add_549
#   t_140 => add_556
#   t_141 => add_559
#   t_142 => add_562
#   t_143 => add_565
#   t_144 => add_568
#   t_145 => add_571
#   t_146 => add_574
#   truediv_182 => div_182
#   truediv_183 => div_183
#   truediv_184 => div_184
#   truediv_185 => div_185
#   truediv_186 => div_186
#   truediv_187 => div_187
#   truediv_188 => div_188
#   truediv_189 => div_189
#   truediv_190 => div_190
#   truediv_191 => div_191
#   truediv_192 => div_192
#   truediv_193 => div_193
#   truediv_194 => div_194
#   truediv_195 => div_195
#   truediv_196 => div_196
#   truediv_197 => div_197
#   truediv_198 => div_198
#   truediv_199 => div_199
#   truediv_200 => div_200
#   truediv_201 => div_201
#   truediv_202 => div_202
#   truediv_203 => div_203
#   truediv_204 => div_204
#   truediv_205 => div_205
#   truediv_206 => div_206
#   truediv_207 => div_207
#   truediv_208 => div_208
#   where_42 => full_default_89, where_66
#   where_43 => full_default_90, where_67
#   where_44 => full_default_92, where_68
#   where_45 => full_default_93, where_69
#   where_46 => full_default_95, where_70
#   where_47 => full_default_96, where_71
#   x_6 => add_502
#   y_6 => add_503
# Graph fragment:
#   %mul_691 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1277, 0.5), kwargs = {})
#   %add_496 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_691, 0.5), kwargs = {})
#   %mul_692 : [num_users=5] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_496, 1680), kwargs = {})
#   %eq_39 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_692, inf), kwargs = {})
#   %full_default_83 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_38 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_692, -inf), kwargs = {})
#   %full_default_82 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan_6 : [num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%mul_692,), kwargs = {})
#   %full_default_81 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_60 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan_6, %full_default_81, %mul_692), kwargs = {})
#   %where_61 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_38, %full_default_82, %where_60), kwargs = {})
#   %where_62 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_39, %full_default_83, %where_61), kwargs = {})
#   %sub_74 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_62, 0.5), kwargs = {})
#   %floor_2 : [num_users=1] = call_function[target=torch.ops.aten.floor.default](args = (%sub_74,), kwargs = {})
#   %convert_element_type_50 : [num_users=5] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%floor_2, torch.int64), kwargs = {})
#   %mul_693 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1278, 0.5), kwargs = {})
#   %add_497 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_693, 0.5), kwargs = {})
#   %sub_73 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %add_497), kwargs = {})
#   %mul_694 : [num_users=5] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_73, 1760), kwargs = {})
#   %eq_41 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_694, inf), kwargs = {})
#   %full_default_86 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_40 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_694, -inf), kwargs = {})
#   %full_default_85 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan_7 : [num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%mul_694,), kwargs = {})
#   %full_default_84 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_63 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan_7, %full_default_84, %mul_694), kwargs = {})
#   %where_64 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_40, %full_default_85, %where_63), kwargs = {})
#   %where_65 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_41, %full_default_86, %where_64), kwargs = {})
#   %sub_75 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_65, 0.5), kwargs = {})
#   %floor_3 : [num_users=1] = call_function[target=torch.ops.aten.floor.default](args = (%sub_75,), kwargs = {})
#   %convert_element_type_51 : [num_users=5] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%floor_3, torch.int64), kwargs = {})
#   %logical_not_26 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_689,), kwargs = {})
#   %any_14 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_26, 0), kwargs = {})
#   %logical_not_27 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_14,), kwargs = {})
#   %gt_53 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%add_495, 0), kwargs = {})
#   %bitwise_and_83 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%logical_not_27, %gt_53), kwargs = {})
#   %abs_65 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%slice_15,), kwargs = {})
#   %le_10 : [num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_65, 1), kwargs = {})
#   %logical_not_28 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%le_10,), kwargs = {})
#   %any_15 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_28, 0), kwargs = {})
#   %logical_not_29 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_15,), kwargs = {})
#   %bitwise_and_84 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_83, %logical_not_29), kwargs = {})
#   %add_500 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_50, 0), kwargs = {})
#   %ge_20 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%add_500, 0), kwargs = {})
#   %lt_14 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%add_500, 1680), kwargs = {})
#   %bitwise_and_88 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge_20, %lt_14), kwargs = {})
#   %add_501 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_51, 0), kwargs = {})
#   %ge_21 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%add_501, 0), kwargs = {})
#   %lt_15 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%add_501, 1760), kwargs = {})
#   %clamp_min_29 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_501, 0), kwargs = {})
#   %clamp_max_21 : [num_users=5] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_29, 1759), kwargs = {})
#   %clamp_min_28 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_500, 0), kwargs = {})
#   %clamp_max_20 : [num_users=5] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_28, 1679), kwargs = {})
#   %index_28 : [num_users=7] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1281, [%clamp_max_21, %clamp_max_20]), kwargs = {})
#   %convert_element_type_52 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%clamp_max_20, torch.float64), kwargs = {})
#   %add_502 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_52, 0.5), kwargs = {})
#   %div_182 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_502, 1680), kwargs = {})
#   %mul_700 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_182, 2), kwargs = {})
#   %sub_82 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_700, 1), kwargs = {})
#   %mul_702 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1285, %sub_82), kwargs = {})
#   %convert_element_type_53 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%clamp_max_21, torch.float64), kwargs = {})
#   %add_503 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_53, 0.5), kwargs = {})
#   %div_183 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_503, 1760), kwargs = {})
#   %mul_701 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_183, 2), kwargs = {})
#   %sub_83 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_701), kwargs = {})
#   %mul_703 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1287, %sub_83), kwargs = {})
#   %add_504 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_702, %mul_703), kwargs = {})
#   %convert_element_type_54 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_28, torch.float64), kwargs = {})
#   %mul_704 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1289, %convert_element_type_54), kwargs = {})
#   %add_505 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_504, %mul_704), kwargs = {})
#   %full_default_88 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_705 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1291, %full_default_88), kwargs = {})
#   %add_506 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_505, %mul_705), kwargs = {})
#   %mul_714 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1309, %sub_82), kwargs = {})
#   %mul_715 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1311, %sub_83), kwargs = {})
#   %add_513 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_714, %mul_715), kwargs = {})
#   %mul_716 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1313, %convert_element_type_54), kwargs = {})
#   %add_514 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_513, %mul_716), kwargs = {})
#   %mul_717 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1315, %full_default_88), kwargs = {})
#   %add_515 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_514, %mul_717), kwargs = {})
#   %abs_67 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_515,), kwargs = {})
#   %gt_54 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_67, 1e-12), kwargs = {})
#   %full_default_89 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_66 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_54, %add_515, %full_default_89), kwargs = {})
#   %div_184 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_506, %where_66), kwargs = {})
#   %mul_718 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1317, %div_184), kwargs = {})
#   %mul_706 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1293, %sub_82), kwargs = {})
#   %mul_707 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1295, %sub_83), kwargs = {})
#   %add_507 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_706, %mul_707), kwargs = {})
#   %mul_708 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1297, %convert_element_type_54), kwargs = {})
#   %add_508 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_507, %mul_708), kwargs = {})
#   %mul_709 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1299, %full_default_88), kwargs = {})
#   %add_509 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_508, %mul_709), kwargs = {})
#   %div_185 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_509, %where_66), kwargs = {})
#   %mul_719 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1319, %div_185), kwargs = {})
#   %add_516 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_718, %mul_719), kwargs = {})
#   %mul_710 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1301, %sub_82), kwargs = {})
#   %mul_711 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1303, %sub_83), kwargs = {})
#   %add_510 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_710, %mul_711), kwargs = {})
#   %mul_712 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1305, %convert_element_type_54), kwargs = {})
#   %add_511 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_510, %mul_712), kwargs = {})
#   %mul_713 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1307, %full_default_88), kwargs = {})
#   %add_512 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_511, %mul_713), kwargs = {})
#   %div_186 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_512, %where_66), kwargs = {})
#   %mul_720 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1321, %div_186), kwargs = {})
#   %add_517 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_516, %mul_720), kwargs = {})
#   %div_187 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_515, %where_66), kwargs = {})
#   %mul_721 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1323, %div_187), kwargs = {})
#   %add_518 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_517, %mul_721), kwargs = {})
#   %mul_730 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1341, %div_184), kwargs = {})
#   %mul_731 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1343, %div_185), kwargs = {})
#   %add_525 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_730, %mul_731), kwargs = {})
#   %mul_732 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1345, %div_186), kwargs = {})
#   %add_526 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_525, %mul_732), kwargs = {})
#   %mul_733 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1347, %div_187), kwargs = {})
#   %add_527 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_526, %mul_733), kwargs = {})
#   %abs_68 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_527,), kwargs = {})
#   %gt_55 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_68, 1e-12), kwargs = {})
#   %full_default_90 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_67 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_55, %add_527, %full_default_90), kwargs = {})
#   %div_188 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_518, %where_67), kwargs = {})
#   %mul_722 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1325, %div_184), kwargs = {})
#   %mul_723 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1327, %div_185), kwargs = {})
#   %add_519 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_722, %mul_723), kwargs = {})
#   %mul_724 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1329, %div_186), kwargs = {})
#   %add_520 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_519, %mul_724), kwargs = {})
#   %mul_725 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1331, %div_187), kwargs = {})
#   %add_521 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_520, %mul_725), kwargs = {})
#   %div_189 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_521, %where_67), kwargs = {})
#   %mul_726 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1333, %div_184), kwargs = {})
#   %mul_727 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1335, %div_185), kwargs = {})
#   %add_522 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_726, %mul_727), kwargs = {})
#   %mul_728 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1337, %div_186), kwargs = {})
#   %add_523 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_522, %mul_728), kwargs = {})
#   %mul_729 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1339, %div_187), kwargs = {})
#   %add_524 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_523, %mul_729), kwargs = {})
#   %div_190 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_524, %where_67), kwargs = {})
#   %add_528 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_502, 1), kwargs = {})
#   %div_191 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_528, 1680), kwargs = {})
#   %mul_734 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_191, 2), kwargs = {})
#   %sub_84 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_734, 1), kwargs = {})
#   %mul_736 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1349, %sub_84), kwargs = {})
#   %div_192 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_503, 1760), kwargs = {})
#   %mul_735 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_192, 2), kwargs = {})
#   %sub_85 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_735), kwargs = {})
#   %mul_737 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1351, %sub_85), kwargs = {})
#   %add_529 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_736, %mul_737), kwargs = {})
#   %convert_element_type_55 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_28, torch.float64), kwargs = {})
#   %mul_738 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1353, %convert_element_type_55), kwargs = {})
#   %add_530 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_529, %mul_738), kwargs = {})
#   %full_default_91 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_739 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1355, %full_default_91), kwargs = {})
#   %add_531 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_530, %mul_739), kwargs = {})
#   %mul_748 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1373, %sub_84), kwargs = {})
#   %mul_749 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1375, %sub_85), kwargs = {})
#   %add_538 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_748, %mul_749), kwargs = {})
#   %mul_750 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1377, %convert_element_type_55), kwargs = {})
#   %add_539 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_538, %mul_750), kwargs = {})
#   %mul_751 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1379, %full_default_91), kwargs = {})
#   %add_540 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_539, %mul_751), kwargs = {})
#   %abs_69 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_540,), kwargs = {})
#   %gt_56 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_69, 1e-12), kwargs = {})
#   %full_default_92 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_68 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_56, %add_540, %full_default_92), kwargs = {})
#   %div_193 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_531, %where_68), kwargs = {})
#   %mul_752 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1381, %div_193), kwargs = {})
#   %mul_740 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1357, %sub_84), kwargs = {})
#   %mul_741 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1359, %sub_85), kwargs = {})
#   %add_532 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_740, %mul_741), kwargs = {})
#   %mul_742 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1361, %convert_element_type_55), kwargs = {})
#   %add_533 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_532, %mul_742), kwargs = {})
#   %mul_743 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1363, %full_default_91), kwargs = {})
#   %add_534 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_533, %mul_743), kwargs = {})
#   %div_194 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_534, %where_68), kwargs = {})
#   %mul_753 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1383, %div_194), kwargs = {})
#   %add_541 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_752, %mul_753), kwargs = {})
#   %mul_744 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1365, %sub_84), kwargs = {})
#   %mul_745 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1367, %sub_85), kwargs = {})
#   %add_535 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_744, %mul_745), kwargs = {})
#   %mul_746 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1369, %convert_element_type_55), kwargs = {})
#   %add_536 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_535, %mul_746), kwargs = {})
#   %mul_747 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1371, %full_default_91), kwargs = {})
#   %add_537 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_536, %mul_747), kwargs = {})
#   %div_195 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_537, %where_68), kwargs = {})
#   %mul_754 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1385, %div_195), kwargs = {})
#   %add_542 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_541, %mul_754), kwargs = {})
#   %div_196 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_540, %where_68), kwargs = {})
#   %mul_755 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1387, %div_196), kwargs = {})
#   %add_543 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_542, %mul_755), kwargs = {})
#   %mul_764 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1405, %div_193), kwargs = {})
#   %mul_765 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1407, %div_194), kwargs = {})
#   %add_550 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_764, %mul_765), kwargs = {})
#   %mul_766 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1409, %div_195), kwargs = {})
#   %add_551 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_550, %mul_766), kwargs = {})
#   %mul_767 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1411, %div_196), kwargs = {})
#   %add_552 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_551, %mul_767), kwargs = {})
#   %abs_70 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_552,), kwargs = {})
#   %gt_57 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_70, 1e-12), kwargs = {})
#   %full_default_93 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_69 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_57, %add_552, %full_default_93), kwargs = {})
#   %div_197 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_543, %where_69), kwargs = {})
#   %mul_756 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1389, %div_193), kwargs = {})
#   %mul_757 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1391, %div_194), kwargs = {})
#   %add_544 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_756, %mul_757), kwargs = {})
#   %mul_758 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1393, %div_195), kwargs = {})
#   %add_545 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_544, %mul_758), kwargs = {})
#   %mul_759 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1395, %div_196), kwargs = {})
#   %add_546 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_545, %mul_759), kwargs = {})
#   %div_198 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_546, %where_69), kwargs = {})
#   %mul_760 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1397, %div_193), kwargs = {})
#   %mul_761 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1399, %div_194), kwargs = {})
#   %add_547 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_760, %mul_761), kwargs = {})
#   %mul_762 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1401, %div_195), kwargs = {})
#   %add_548 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_547, %mul_762), kwargs = {})
#   %mul_763 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1403, %div_196), kwargs = {})
#   %add_549 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_548, %mul_763), kwargs = {})
#   %div_199 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_549, %where_69), kwargs = {})
#   %div_200 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_502, 1680), kwargs = {})
#   %mul_768 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_200, 2), kwargs = {})
#   %sub_87 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_768, 1), kwargs = {})
#   %mul_770 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1413, %sub_87), kwargs = {})
#   %add_553 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_503, 1), kwargs = {})
#   %div_201 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_553, 1760), kwargs = {})
#   %mul_769 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_201, 2), kwargs = {})
#   %sub_88 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_769), kwargs = {})
#   %mul_771 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1415, %sub_88), kwargs = {})
#   %add_554 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_770, %mul_771), kwargs = {})
#   %convert_element_type_56 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_28, torch.float64), kwargs = {})
#   %mul_772 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1417, %convert_element_type_56), kwargs = {})
#   %add_555 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_554, %mul_772), kwargs = {})
#   %full_default_94 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_773 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1419, %full_default_94), kwargs = {})
#   %add_556 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_555, %mul_773), kwargs = {})
#   %mul_782 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1437, %sub_87), kwargs = {})
#   %mul_783 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1439, %sub_88), kwargs = {})
#   %add_563 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_782, %mul_783), kwargs = {})
#   %mul_784 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1441, %convert_element_type_56), kwargs = {})
#   %add_564 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_563, %mul_784), kwargs = {})
#   %mul_785 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1443, %full_default_94), kwargs = {})
#   %add_565 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_564, %mul_785), kwargs = {})
#   %abs_71 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_565,), kwargs = {})
#   %gt_58 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_71, 1e-12), kwargs = {})
#   %full_default_95 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_70 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_58, %add_565, %full_default_95), kwargs = {})
#   %div_202 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_556, %where_70), kwargs = {})
#   %mul_786 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1445, %div_202), kwargs = {})
#   %mul_774 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1421, %sub_87), kwargs = {})
#   %mul_775 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1423, %sub_88), kwargs = {})
#   %add_557 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_774, %mul_775), kwargs = {})
#   %mul_776 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1425, %convert_element_type_56), kwargs = {})
#   %add_558 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_557, %mul_776), kwargs = {})
#   %mul_777 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1427, %full_default_94), kwargs = {})
#   %add_559 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_558, %mul_777), kwargs = {})
#   %div_203 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_559, %where_70), kwargs = {})
#   %mul_787 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1447, %div_203), kwargs = {})
#   %add_566 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_786, %mul_787), kwargs = {})
#   %mul_778 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1429, %sub_87), kwargs = {})
#   %mul_779 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1431, %sub_88), kwargs = {})
#   %add_560 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_778, %mul_779), kwargs = {})
#   %mul_780 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1433, %convert_element_type_56), kwargs = {})
#   %add_561 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_560, %mul_780), kwargs = {})
#   %mul_781 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1435, %full_default_94), kwargs = {})
#   %add_562 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_561, %mul_781), kwargs = {})
#   %div_204 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_562, %where_70), kwargs = {})
#   %mul_788 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1449, %div_204), kwargs = {})
#   %add_567 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_566, %mul_788), kwargs = {})
#   %div_205 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_565, %where_70), kwargs = {})
#   %mul_789 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1451, %div_205), kwargs = {})
#   %add_568 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_567, %mul_789), kwargs = {})
#   %mul_798 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1469, %div_202), kwargs = {})
#   %mul_799 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1471, %div_203), kwargs = {})
#   %add_575 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_798, %mul_799), kwargs = {})
#   %mul_800 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1473, %div_204), kwargs = {})
#   %add_576 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_575, %mul_800), kwargs = {})
#   %mul_801 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1475, %div_205), kwargs = {})
#   %add_577 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_576, %mul_801), kwargs = {})
#   %abs_72 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_577,), kwargs = {})
#   %gt_59 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_72, 1e-12), kwargs = {})
#   %full_default_96 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_71 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_59, %add_577, %full_default_96), kwargs = {})
#   %div_206 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_568, %where_71), kwargs = {})
#   %mul_790 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1453, %div_202), kwargs = {})
#   %mul_791 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1455, %div_203), kwargs = {})
#   %add_569 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_790, %mul_791), kwargs = {})
#   %mul_792 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1457, %div_204), kwargs = {})
#   %add_570 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_569, %mul_792), kwargs = {})
#   %mul_793 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1459, %div_205), kwargs = {})
#   %add_571 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_570, %mul_793), kwargs = {})
#   %div_207 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_571, %where_71), kwargs = {})
#   %mul_794 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1461, %div_202), kwargs = {})
#   %mul_795 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1463, %div_203), kwargs = {})
#   %add_572 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_794, %mul_795), kwargs = {})
#   %mul_796 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1465, %div_204), kwargs = {})
#   %add_573 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_572, %mul_796), kwargs = {})
#   %mul_797 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1467, %div_205), kwargs = {})
#   %add_574 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_573, %mul_797), kwargs = {})
#   %div_208 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_574, %where_71), kwargs = {})
triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_div_floor_ge_gt_index_le_lt_mul_nan_to_num_ones_like_rsub_scalar_tensor_sub_where_9 = async_compile.triton('triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_div_floor_ge_gt_index_le_lt_mul_nan_to_num_ones_like_rsub_scalar_tensor_sub_where_9', '''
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
''', device_str='cuda')


# kernel path: /data2/syq/stereo-oidn-seven-comparison-20261022/inductor/4v/c4vsag2nr3zrkdf3rxaqlaz2vqnltru7wea6djl75bitcmykdsx5.py
# Topologically Sorted Source Nodes: [tw_1, mul_669, add_496, px_1, nan_to_num_6, sub_74, floor_2, bx_1, mul_671, add_497, sub_73, py_1, nan_to_num_7, sub_75, floor_3, by_1, sub_69, norm_19, sub_72, norm_20, fp_5, isfinite_19, and__81, gt_51, valid_5, ge_19, and__85, le_11, and__86, isfinite_21, all_16, projvalid_1, and__96, and__89, inside_4, and__97, getitem_666, isfinite_22, ge_22, and__91, lt_16, and__92, isfinite_23, all_17, and__93, sub_86, norm_22, sub_89, norm_23, fp_6, sw_4, sub_91, delta_4, and__147, ix_7, ge_32, lt_23, and__139, iy_7, ge_33, and__140, lt_24, inside_7, and__148, sy_7, sx_7, getitem_978, double_47, x_9, truediv_275, mul_996, sub_118, mul_998, double_48, y_9, truediv_276, mul_997, sub_119, mul_999, add_741, double_49, mul_1000, add_742, ones_like_29, mul_1001, t_189, mul_1010, mul_1011, add_750, mul_1012, add_751, mul_1013, t_192, abs_66, gt_81, where_63, truediv_277, mul_1014, mul_1002, mul_1003, add_744, mul_1004, add_745, mul_1005, t_190, truediv_278, mul_1015, add_753, mul_1006, mul_1007, add_747, mul_1008, add_748, mul_1009, t_191, truediv_279, mul_1016, add_754, truediv_280, mul_1017, t_193, mul_1026, mul_1027, add_762, mul_1028, add_763, mul_1029, add_764, abs_67, gt_82, where_64, truediv_281, mul_1018, mul_1019, add_756, mul_1020, add_757, mul_1021, t_194, truediv_282, mul_1022, mul_1023, add_759, mul_1024, add_760, mul_1025, t_195, truediv_283, add_765, truediv_284, mul_1030, sub_120, mul_1032, truediv_285, mul_1031, sub_121, mul_1033, add_766, double_50, mul_1034, add_767, ones_like_30, mul_1035, t_196, mul_1044, mul_1045, add_775, mul_1046, add_776, mul_1047, t_199, abs_68, gt_83, where_65, truediv_286, mul_1048, mul_1036, mul_1037, add_769, mul_1038, add_770, mul_1039, t_197, truediv_287, mul_1049, add_778, mul_1040, mul_1041, add_772, mul_1042, add_773, mul_1043, t_198, truediv_288, mul_1050, add_779, truediv_289, mul_1051, t_200, mul_1060, mul_1061, add_787, mul_1062, add_788, mul_1063, add_789, abs_69, gt_84, where_66, truediv_290, mul_1052, mul_1053, add_781, mul_1054, add_782, mul_1055, t_201, truediv_291, mul_1056, mul_1057, add_784, mul_1058, add_785, mul_1059, t_202, truediv_292, truediv_293, mul_1064, sub_123, mul_1066, add_790, truediv_294, mul_1065, sub_124, mul_1067, add_791, double_51, mul_1068, add_792, ones_like_31, mul_1069, t_203, mul_1078, mul_1079, add_800, mul_1080, add_801, mul_1081, t_206, abs_70, gt_85, where_67, truediv_295, mul_1082, mul_1070, mul_1071, add_794, mul_1072, add_795, mul_1073, t_204, truediv_296, mul_1083, add_803, mul_1074, mul_1075, add_797, mul_1076, add_798, mul_1077, t_205, truediv_297, mul_1084, add_804, truediv_298, mul_1085, t_207, mul_1094, mul_1095, add_812, mul_1096, add_813, mul_1097, add_814, abs_71, gt_86, where_68, truediv_299, mul_1086, mul_1087, add_806, mul_1088, add_807, mul_1089, t_208, truediv_300, mul_1090, mul_1091, add_809, mul_1092, add_810, mul_1093, t_209, truediv_301], Original ATen: [aten._to_copy, aten.mul, aten.add, aten.nan_to_num, aten.sub, aten.floor, aten.rsub, aten.linalg_vector_norm, aten.maximum, aten.eq, aten.abs, aten.ne, aten.bitwise_and, aten.gt, aten.ge, aten.le, aten.all, aten.index, aten.lt, aten.clamp, aten.div, aten.ones_like, aten.scalar_tensor, aten.where]
# Source node to ATen node mapping:
#   abs_66 => abs_97
#   abs_67 => abs_98
#   abs_68 => abs_99
#   abs_69 => abs_100
#   abs_70 => abs_101
#   abs_71 => abs_102
#   add_496 => add_496
#   add_497 => add_497
#   add_741 => add_741
#   add_742 => add_742
#   add_744 => add_744
#   add_745 => add_745
#   add_747 => add_747
#   add_748 => add_748
#   add_750 => add_750
#   add_751 => add_751
#   add_753 => add_753
#   add_754 => add_754
#   add_756 => add_756
#   add_757 => add_757
#   add_759 => add_759
#   add_760 => add_760
#   add_762 => add_762
#   add_763 => add_763
#   add_764 => add_764
#   add_765 => add_765
#   add_766 => add_766
#   add_767 => add_767
#   add_769 => add_769
#   add_770 => add_770
#   add_772 => add_772
#   add_773 => add_773
#   add_775 => add_775
#   add_776 => add_776
#   add_778 => add_778
#   add_779 => add_779
#   add_781 => add_781
#   add_782 => add_782
#   add_784 => add_784
#   add_785 => add_785
#   add_787 => add_787
#   add_788 => add_788
#   add_789 => add_789
#   add_790 => add_790
#   add_791 => add_791
#   add_792 => add_792
#   add_794 => add_794
#   add_795 => add_795
#   add_797 => add_797
#   add_798 => add_798
#   add_800 => add_800
#   add_801 => add_801
#   add_803 => add_803
#   add_804 => add_804
#   add_806 => add_806
#   add_807 => add_807
#   add_809 => add_809
#   add_810 => add_810
#   add_812 => add_812
#   add_813 => add_813
#   add_814 => add_814
#   all_16 => any_16, logical_not_30, logical_not_31
#   all_17 => any_17, logical_not_32, logical_not_33
#   and__139 => bitwise_and_139
#   and__140 => bitwise_and_140
#   and__147 => bitwise_and_147
#   and__148 => bitwise_and_148
#   and__81 => bitwise_and_81
#   and__85 => bitwise_and_85
#   and__86 => bitwise_and_86
#   and__89 => bitwise_and_89
#   and__91 => bitwise_and_91
#   and__92 => bitwise_and_92
#   and__93 => bitwise_and_93
#   and__96 => bitwise_and_96
#   and__97 => bitwise_and_97
#   bx_1 => convert_element_type_50
#   by_1 => convert_element_type_51
#   delta_4 => pow_51, pow_52, sum_31
#   double_47 => convert_element_type_76
#   double_48 => convert_element_type_77
#   double_49 => convert_element_type_78
#   double_50 => convert_element_type_79
#   double_51 => convert_element_type_80
#   floor_2 => floor_2
#   floor_3 => floor_3
#   fp_5 => maximum_5
#   fp_6 => maximum_6
#   ge_19 => ge_19
#   ge_22 => ge_22
#   ge_32 => ge_32
#   ge_33 => ge_33
#   getitem_666 => index_28
#   getitem_978 => index_46
#   gt_51 => gt_51
#   gt_81 => gt_81
#   gt_82 => gt_82
#   gt_83 => gt_83
#   gt_84 => gt_84
#   gt_85 => gt_85
#   gt_86 => gt_86
#   inside_4 => bitwise_and_90
#   inside_7 => bitwise_and_141
#   isfinite_19 => abs_62, eq_35, mul_672, ne_19
#   isfinite_21 => abs_66, eq_37, mul_690, ne_21
#   isfinite_22 => abs_73, eq_42, mul_802, ne_22
#   isfinite_23 => abs_74, eq_43, mul_803, ne_23
#   ix_7 => add_737
#   iy_7 => add_738
#   le_11 => le_11
#   lt_16 => lt_16
#   lt_23 => lt_23
#   lt_24 => lt_24
#   mul_1000 => mul_1031
#   mul_1001 => mul_1032
#   mul_1002 => mul_1033
#   mul_1003 => mul_1034
#   mul_1004 => mul_1035
#   mul_1005 => mul_1036
#   mul_1006 => mul_1037
#   mul_1007 => mul_1038
#   mul_1008 => mul_1039
#   mul_1009 => mul_1040
#   mul_1010 => mul_1041
#   mul_1011 => mul_1042
#   mul_1012 => mul_1043
#   mul_1013 => mul_1044
#   mul_1014 => mul_1045
#   mul_1015 => mul_1046
#   mul_1016 => mul_1047
#   mul_1017 => mul_1048
#   mul_1018 => mul_1049
#   mul_1019 => mul_1050
#   mul_1020 => mul_1051
#   mul_1021 => mul_1052
#   mul_1022 => mul_1053
#   mul_1023 => mul_1054
#   mul_1024 => mul_1055
#   mul_1025 => mul_1056
#   mul_1026 => mul_1057
#   mul_1027 => mul_1058
#   mul_1028 => mul_1059
#   mul_1029 => mul_1060
#   mul_1030 => mul_1061
#   mul_1031 => mul_1062
#   mul_1032 => mul_1063
#   mul_1033 => mul_1064
#   mul_1034 => mul_1065
#   mul_1035 => mul_1066
#   mul_1036 => mul_1067
#   mul_1037 => mul_1068
#   mul_1038 => mul_1069
#   mul_1039 => mul_1070
#   mul_1040 => mul_1071
#   mul_1041 => mul_1072
#   mul_1042 => mul_1073
#   mul_1043 => mul_1074
#   mul_1044 => mul_1075
#   mul_1045 => mul_1076
#   mul_1046 => mul_1077
#   mul_1047 => mul_1078
#   mul_1048 => mul_1079
#   mul_1049 => mul_1080
#   mul_1050 => mul_1081
#   mul_1051 => mul_1082
#   mul_1052 => mul_1083
#   mul_1053 => mul_1084
#   mul_1054 => mul_1085
#   mul_1055 => mul_1086
#   mul_1056 => mul_1087
#   mul_1057 => mul_1088
#   mul_1058 => mul_1089
#   mul_1059 => mul_1090
#   mul_1060 => mul_1091
#   mul_1061 => mul_1092
#   mul_1062 => mul_1093
#   mul_1063 => mul_1094
#   mul_1064 => mul_1095
#   mul_1065 => mul_1096
#   mul_1066 => mul_1097
#   mul_1067 => mul_1098
#   mul_1068 => mul_1099
#   mul_1069 => mul_1100
#   mul_1070 => mul_1101
#   mul_1071 => mul_1102
#   mul_1072 => mul_1103
#   mul_1073 => mul_1104
#   mul_1074 => mul_1105
#   mul_1075 => mul_1106
#   mul_1076 => mul_1107
#   mul_1077 => mul_1108
#   mul_1078 => mul_1109
#   mul_1079 => mul_1110
#   mul_1080 => mul_1111
#   mul_1081 => mul_1112
#   mul_1082 => mul_1113
#   mul_1083 => mul_1114
#   mul_1084 => mul_1115
#   mul_1085 => mul_1116
#   mul_1086 => mul_1117
#   mul_1087 => mul_1118
#   mul_1088 => mul_1119
#   mul_1089 => mul_1120
#   mul_1090 => mul_1121
#   mul_1091 => mul_1122
#   mul_1092 => mul_1123
#   mul_1093 => mul_1124
#   mul_1094 => mul_1125
#   mul_1095 => mul_1126
#   mul_1096 => mul_1127
#   mul_1097 => mul_1128
#   mul_669 => mul_691
#   mul_671 => mul_693
#   mul_996 => mul_1027
#   mul_997 => mul_1028
#   mul_998 => mul_1029
#   mul_999 => mul_1030
#   nan_to_num_6 => eq_38, eq_39, full_default_81, full_default_82, full_default_83, isnan_6, where_60, where_61, where_62
#   nan_to_num_7 => eq_40, eq_41, full_default_84, full_default_85, full_default_86, isnan_7, where_63, where_64, where_65
#   norm_19 => pow_39, pow_40, sum_24
#   norm_20 => pow_41, pow_42, sum_25
#   norm_22 => pow_45, pow_46, sum_27
#   norm_23 => pow_47, pow_48, sum_28
#   ones_like_29 => full_default_127
#   ones_like_30 => full_default_130
#   ones_like_31 => full_default_133
#   projvalid_1 => bitwise_and_87
#   px_1 => mul_692
#   py_1 => mul_694
#   sub_118 => sub_118
#   sub_119 => sub_119
#   sub_120 => sub_120
#   sub_121 => sub_121
#   sub_123 => sub_123
#   sub_124 => sub_124
#   sub_69 => sub_69
#   sub_72 => sub_72
#   sub_73 => sub_73
#   sub_74 => sub_74
#   sub_75 => sub_75
#   sub_86 => sub_86
#   sub_89 => sub_89
#   sub_91 => sub_91
#   sw_4 => convert_element_type_57
#   sx_7 => clamp_max_35, clamp_min_46
#   sy_7 => clamp_max_36, clamp_min_47
#   t_189 => add_743
#   t_190 => add_746
#   t_191 => add_749
#   t_192 => add_752
#   t_193 => add_755
#   t_194 => add_758
#   t_195 => add_761
#   t_196 => add_768
#   t_197 => add_771
#   t_198 => add_774
#   t_199 => add_777
#   t_200 => add_780
#   t_201 => add_783
#   t_202 => add_786
#   t_203 => add_793
#   t_204 => add_796
#   t_205 => add_799
#   t_206 => add_802
#   t_207 => add_805
#   t_208 => add_808
#   t_209 => add_811
#   truediv_275 => div_275
#   truediv_276 => div_276
#   truediv_277 => div_277
#   truediv_278 => div_278
#   truediv_279 => div_279
#   truediv_280 => div_280
#   truediv_281 => div_281
#   truediv_282 => div_282
#   truediv_283 => div_283
#   truediv_284 => div_284
#   truediv_285 => div_285
#   truediv_286 => div_286
#   truediv_287 => div_287
#   truediv_288 => div_288
#   truediv_289 => div_289
#   truediv_290 => div_290
#   truediv_291 => div_291
#   truediv_292 => div_292
#   truediv_293 => div_293
#   truediv_294 => div_294
#   truediv_295 => div_295
#   truediv_296 => div_296
#   truediv_297 => div_297
#   truediv_298 => div_298
#   truediv_299 => div_299
#   truediv_300 => div_300
#   truediv_301 => div_301
#   tw_1 => convert_element_type_47
#   valid_5 => bitwise_and_82
#   where_63 => full_default_128, where_96
#   where_64 => full_default_129, where_97
#   where_65 => full_default_131, where_98
#   where_66 => full_default_132, where_99
#   where_67 => full_default_134, where_100
#   where_68 => full_default_135, where_101
#   x_9 => add_739
#   y_9 => add_740
# Graph fragment:
#   %convert_element_type_47 : [num_users=7] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_17, torch.float32), kwargs = {})
#   %mul_691 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1277, 0.5), kwargs = {})
#   %add_496 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_691, 0.5), kwargs = {})
#   %mul_692 : [num_users=5] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_496, 1680), kwargs = {})
#   %eq_39 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_692, inf), kwargs = {})
#   %full_default_83 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_38 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_692, -inf), kwargs = {})
#   %full_default_82 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan_6 : [num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%mul_692,), kwargs = {})
#   %full_default_81 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_60 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan_6, %full_default_81, %mul_692), kwargs = {})
#   %where_61 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_38, %full_default_82, %where_60), kwargs = {})
#   %where_62 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_39, %full_default_83, %where_61), kwargs = {})
#   %sub_74 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_62, 0.5), kwargs = {})
#   %floor_2 : [num_users=1] = call_function[target=torch.ops.aten.floor.default](args = (%sub_74,), kwargs = {})
#   %convert_element_type_50 : [num_users=5] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%floor_2, torch.int64), kwargs = {})
#   %mul_693 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1278, 0.5), kwargs = {})
#   %add_497 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_693, 0.5), kwargs = {})
#   %sub_73 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %add_497), kwargs = {})
#   %mul_694 : [num_users=5] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_73, 1760), kwargs = {})
#   %eq_41 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_694, inf), kwargs = {})
#   %full_default_86 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_40 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_694, -inf), kwargs = {})
#   %full_default_85 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan_7 : [num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%mul_694,), kwargs = {})
#   %full_default_84 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_63 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan_7, %full_default_84, %mul_694), kwargs = {})
#   %where_64 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_40, %full_default_85, %where_63), kwargs = {})
#   %where_65 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_41, %full_default_86, %where_64), kwargs = {})
#   %sub_75 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_65, 0.5), kwargs = {})
#   %floor_3 : [num_users=1] = call_function[target=torch.ops.aten.floor.default](args = (%sub_75,), kwargs = {})
#   %convert_element_type_51 : [num_users=5] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%floor_3, torch.int64), kwargs = {})
#   %sub_69 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_18, %view_17), kwargs = {})
#   %pow_39 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_69, 2), kwargs = {})
#   %sum_24 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_39, [0]), kwargs = {})
#   %pow_40 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_24, 0.5), kwargs = {})
#   %sub_72 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_19, %view_17), kwargs = {})
#   %pow_41 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_72, 2), kwargs = {})
#   %sum_25 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_41, [0]), kwargs = {})
#   %pow_42 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_25, 0.5), kwargs = {})
#   %maximum_5 : [num_users=4] = call_function[target=torch.ops.aten.maximum.default](args = (%pow_40, %pow_42), kwargs = {})
#   %eq_35 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%maximum_5, %maximum_5), kwargs = {})
#   %abs_62 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%maximum_5,), kwargs = {})
#   %ne_19 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_62, inf), kwargs = {})
#   %mul_672 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_35, %ne_19), kwargs = {})
#   %bitwise_and_81 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_80, %mul_672), kwargs = {})
#   %gt_51 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%maximum_5, 1e-10), kwargs = {})
#   %bitwise_and_82 : [num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_81, %gt_51), kwargs = {})
#   %ge_19 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%select_1275, 0), kwargs = {})
#   %bitwise_and_85 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_84, %ge_19), kwargs = {})
#   %le_11 : [num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%select_1276, 1), kwargs = {})
#   %bitwise_and_86 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_85, %le_11), kwargs = {})
#   %eq_37 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%convert_element_type_47, %convert_element_type_47), kwargs = {})
#   %abs_66 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%convert_element_type_47,), kwargs = {})
#   %ne_21 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_66, inf), kwargs = {})
#   %mul_690 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_37, %ne_21), kwargs = {})
#   %logical_not_30 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_690,), kwargs = {})
#   %any_16 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_30, 0), kwargs = {})
#   %logical_not_31 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_16,), kwargs = {})
#   %bitwise_and_87 : [num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_86, %logical_not_31), kwargs = {})
#   %bitwise_and_96 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_82, %bitwise_and_87), kwargs = {})
#   %bitwise_and_89 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_88, %ge_21), kwargs = {})
#   %bitwise_and_90 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_89, %lt_15), kwargs = {})
#   %bitwise_and_97 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_96, %bitwise_and_90), kwargs = {})
#   %index_28 : [num_users=7] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1281, [%clamp_max_21, %clamp_max_20]), kwargs = {})
#   %eq_42 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_28, %index_28), kwargs = {})
#   %abs_73 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%index_28,), kwargs = {})
#   %ne_22 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_73, inf), kwargs = {})
#   %mul_802 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_42, %ne_22), kwargs = {})
#   %ge_22 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%index_28, 0), kwargs = {})
#   %bitwise_and_91 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%mul_802, %ge_22), kwargs = {})
#   %lt_16 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%index_28, 1), kwargs = {})
#   %bitwise_and_92 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_91, %lt_16), kwargs = {})
#   %eq_43 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%view_22, %view_22), kwargs = {})
#   %abs_74 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%view_22,), kwargs = {})
#   %ne_23 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_74, inf), kwargs = {})
#   %mul_803 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_43, %ne_23), kwargs = {})
#   %logical_not_32 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_803,), kwargs = {})
#   %any_17 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_32, 0), kwargs = {})
#   %logical_not_33 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_17,), kwargs = {})
#   %bitwise_and_93 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_92, %logical_not_33), kwargs = {})
#   %sub_86 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_23, %view_22), kwargs = {})
#   %pow_45 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_86, 2), kwargs = {})
#   %sum_27 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_45, [0]), kwargs = {})
#   %pow_46 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_27, 0.5), kwargs = {})
#   %sub_89 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_24, %view_22), kwargs = {})
#   %pow_47 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_89, 2), kwargs = {})
#   %sum_28 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_47, [0]), kwargs = {})
#   %pow_48 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_28, 0.5), kwargs = {})
#   %maximum_6 : [num_users=3] = call_function[target=torch.ops.aten.maximum.default](args = (%pow_46, %pow_48), kwargs = {})
#   %convert_element_type_57 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_22, torch.float32), kwargs = {})
#   %sub_91 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type_57, %convert_element_type_47), kwargs = {})
#   %pow_51 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_91, 2), kwargs = {})
#   %sum_31 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_51, [0]), kwargs = {})
#   %pow_52 : [num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_31, 0.5), kwargs = {})
#   %bitwise_and_147 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_82, %bitwise_and_87), kwargs = {})
#   %add_737 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_50, 1), kwargs = {})
#   %ge_32 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%add_737, 0), kwargs = {})
#   %lt_23 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%add_737, 1680), kwargs = {})
#   %bitwise_and_139 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge_32, %lt_23), kwargs = {})
#   %add_738 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_51, 1), kwargs = {})
#   %ge_33 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%add_738, 0), kwargs = {})
#   %bitwise_and_140 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_139, %ge_33), kwargs = {})
#   %lt_24 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%add_738, 1760), kwargs = {})
#   %bitwise_and_141 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_140, %lt_24), kwargs = {})
#   %bitwise_and_148 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_147, %bitwise_and_141), kwargs = {})
#   %clamp_min_47 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_738, 0), kwargs = {})
#   %clamp_max_36 : [num_users=5] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_47, 1759), kwargs = {})
#   %clamp_min_46 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_737, 0), kwargs = {})
#   %clamp_max_35 : [num_users=5] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_46, 1679), kwargs = {})
#   %index_46 : [num_users=7] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1890, [%clamp_max_36, %clamp_max_35]), kwargs = {})
#   %convert_element_type_76 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%clamp_max_35, torch.float64), kwargs = {})
#   %add_739 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_76, 0.5), kwargs = {})
#   %div_275 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_739, 1680), kwargs = {})
#   %mul_1027 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_275, 2), kwargs = {})
#   %sub_118 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_1027, 1), kwargs = {})
#   %mul_1029 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1894, %sub_118), kwargs = {})
#   %convert_element_type_77 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%clamp_max_36, torch.float64), kwargs = {})
#   %add_740 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_77, 0.5), kwargs = {})
#   %div_276 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_740, 1760), kwargs = {})
#   %mul_1028 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_276, 2), kwargs = {})
#   %sub_119 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_1028), kwargs = {})
#   %mul_1030 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1896, %sub_119), kwargs = {})
#   %add_741 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1029, %mul_1030), kwargs = {})
#   %convert_element_type_78 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_46, torch.float64), kwargs = {})
#   %mul_1031 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1898, %convert_element_type_78), kwargs = {})
#   %add_742 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_741, %mul_1031), kwargs = {})
#   %full_default_127 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_1032 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1900, %full_default_127), kwargs = {})
#   %add_743 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_742, %mul_1032), kwargs = {})
#   %mul_1041 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1918, %sub_118), kwargs = {})
#   %mul_1042 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1920, %sub_119), kwargs = {})
#   %add_750 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1041, %mul_1042), kwargs = {})
#   %mul_1043 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1922, %convert_element_type_78), kwargs = {})
#   %add_751 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_750, %mul_1043), kwargs = {})
#   %mul_1044 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1924, %full_default_127), kwargs = {})
#   %add_752 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_751, %mul_1044), kwargs = {})
#   %abs_97 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_752,), kwargs = {})
#   %gt_81 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_97, 1e-12), kwargs = {})
#   %full_default_128 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_96 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_81, %add_752, %full_default_128), kwargs = {})
#   %div_277 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_743, %where_96), kwargs = {})
#   %mul_1045 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1926, %div_277), kwargs = {})
#   %mul_1033 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1902, %sub_118), kwargs = {})
#   %mul_1034 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1904, %sub_119), kwargs = {})
#   %add_744 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1033, %mul_1034), kwargs = {})
#   %mul_1035 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1906, %convert_element_type_78), kwargs = {})
#   %add_745 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_744, %mul_1035), kwargs = {})
#   %mul_1036 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1908, %full_default_127), kwargs = {})
#   %add_746 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_745, %mul_1036), kwargs = {})
#   %div_278 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_746, %where_96), kwargs = {})
#   %mul_1046 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1928, %div_278), kwargs = {})
#   %add_753 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1045, %mul_1046), kwargs = {})
#   %mul_1037 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1910, %sub_118), kwargs = {})
#   %mul_1038 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1912, %sub_119), kwargs = {})
#   %add_747 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1037, %mul_1038), kwargs = {})
#   %mul_1039 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1914, %convert_element_type_78), kwargs = {})
#   %add_748 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_747, %mul_1039), kwargs = {})
#   %mul_1040 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1916, %full_default_127), kwargs = {})
#   %add_749 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_748, %mul_1040), kwargs = {})
#   %div_279 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_749, %where_96), kwargs = {})
#   %mul_1047 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1930, %div_279), kwargs = {})
#   %add_754 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_753, %mul_1047), kwargs = {})
#   %div_280 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_752, %where_96), kwargs = {})
#   %mul_1048 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1932, %div_280), kwargs = {})
#   %add_755 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_754, %mul_1048), kwargs = {})
#   %mul_1057 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1950, %div_277), kwargs = {})
#   %mul_1058 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1952, %div_278), kwargs = {})
#   %add_762 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1057, %mul_1058), kwargs = {})
#   %mul_1059 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1954, %div_279), kwargs = {})
#   %add_763 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_762, %mul_1059), kwargs = {})
#   %mul_1060 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1956, %div_280), kwargs = {})
#   %add_764 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_763, %mul_1060), kwargs = {})
#   %abs_98 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_764,), kwargs = {})
#   %gt_82 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_98, 1e-12), kwargs = {})
#   %full_default_129 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_97 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_82, %add_764, %full_default_129), kwargs = {})
#   %div_281 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_755, %where_97), kwargs = {})
#   %mul_1049 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1934, %div_277), kwargs = {})
#   %mul_1050 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1936, %div_278), kwargs = {})
#   %add_756 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1049, %mul_1050), kwargs = {})
#   %mul_1051 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1938, %div_279), kwargs = {})
#   %add_757 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_756, %mul_1051), kwargs = {})
#   %mul_1052 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1940, %div_280), kwargs = {})
#   %add_758 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_757, %mul_1052), kwargs = {})
#   %div_282 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_758, %where_97), kwargs = {})
#   %mul_1053 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1942, %div_277), kwargs = {})
#   %mul_1054 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1944, %div_278), kwargs = {})
#   %add_759 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1053, %mul_1054), kwargs = {})
#   %mul_1055 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1946, %div_279), kwargs = {})
#   %add_760 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_759, %mul_1055), kwargs = {})
#   %mul_1056 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1948, %div_280), kwargs = {})
#   %add_761 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_760, %mul_1056), kwargs = {})
#   %div_283 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_761, %where_97), kwargs = {})
#   %add_765 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_739, 1), kwargs = {})
#   %div_284 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_765, 1680), kwargs = {})
#   %mul_1061 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_284, 2), kwargs = {})
#   %sub_120 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_1061, 1), kwargs = {})
#   %mul_1063 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1958, %sub_120), kwargs = {})
#   %div_285 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_740, 1760), kwargs = {})
#   %mul_1062 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_285, 2), kwargs = {})
#   %sub_121 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_1062), kwargs = {})
#   %mul_1064 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1960, %sub_121), kwargs = {})
#   %add_766 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1063, %mul_1064), kwargs = {})
#   %convert_element_type_79 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_46, torch.float64), kwargs = {})
#   %mul_1065 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1962, %convert_element_type_79), kwargs = {})
#   %add_767 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_766, %mul_1065), kwargs = {})
#   %full_default_130 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_1066 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1964, %full_default_130), kwargs = {})
#   %add_768 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_767, %mul_1066), kwargs = {})
#   %mul_1075 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1982, %sub_120), kwargs = {})
#   %mul_1076 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1984, %sub_121), kwargs = {})
#   %add_775 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1075, %mul_1076), kwargs = {})
#   %mul_1077 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1986, %convert_element_type_79), kwargs = {})
#   %add_776 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_775, %mul_1077), kwargs = {})
#   %mul_1078 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1988, %full_default_130), kwargs = {})
#   %add_777 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_776, %mul_1078), kwargs = {})
#   %abs_99 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_777,), kwargs = {})
#   %gt_83 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_99, 1e-12), kwargs = {})
#   %full_default_131 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_98 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_83, %add_777, %full_default_131), kwargs = {})
#   %div_286 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_768, %where_98), kwargs = {})
#   %mul_1079 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1990, %div_286), kwargs = {})
#   %mul_1067 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1966, %sub_120), kwargs = {})
#   %mul_1068 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1968, %sub_121), kwargs = {})
#   %add_769 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1067, %mul_1068), kwargs = {})
#   %mul_1069 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1970, %convert_element_type_79), kwargs = {})
#   %add_770 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_769, %mul_1069), kwargs = {})
#   %mul_1070 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1972, %full_default_130), kwargs = {})
#   %add_771 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_770, %mul_1070), kwargs = {})
#   %div_287 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_771, %where_98), kwargs = {})
#   %mul_1080 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1992, %div_287), kwargs = {})
#   %add_778 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1079, %mul_1080), kwargs = {})
#   %mul_1071 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1974, %sub_120), kwargs = {})
#   %mul_1072 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1976, %sub_121), kwargs = {})
#   %add_772 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1071, %mul_1072), kwargs = {})
#   %mul_1073 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1978, %convert_element_type_79), kwargs = {})
#   %add_773 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_772, %mul_1073), kwargs = {})
#   %mul_1074 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1980, %full_default_130), kwargs = {})
#   %add_774 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_773, %mul_1074), kwargs = {})
#   %div_288 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_774, %where_98), kwargs = {})
#   %mul_1081 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1994, %div_288), kwargs = {})
#   %add_779 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_778, %mul_1081), kwargs = {})
#   %div_289 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_777, %where_98), kwargs = {})
#   %mul_1082 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1996, %div_289), kwargs = {})
#   %add_780 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_779, %mul_1082), kwargs = {})
#   %mul_1091 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2014, %div_286), kwargs = {})
#   %mul_1092 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2016, %div_287), kwargs = {})
#   %add_787 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1091, %mul_1092), kwargs = {})
#   %mul_1093 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2018, %div_288), kwargs = {})
#   %add_788 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_787, %mul_1093), kwargs = {})
#   %mul_1094 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2020, %div_289), kwargs = {})
#   %add_789 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_788, %mul_1094), kwargs = {})
#   %abs_100 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_789,), kwargs = {})
#   %gt_84 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_100, 1e-12), kwargs = {})
#   %full_default_132 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_99 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_84, %add_789, %full_default_132), kwargs = {})
#   %div_290 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_780, %where_99), kwargs = {})
#   %mul_1083 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1998, %div_286), kwargs = {})
#   %mul_1084 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2000, %div_287), kwargs = {})
#   %add_781 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1083, %mul_1084), kwargs = {})
#   %mul_1085 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2002, %div_288), kwargs = {})
#   %add_782 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_781, %mul_1085), kwargs = {})
#   %mul_1086 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2004, %div_289), kwargs = {})
#   %add_783 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_782, %mul_1086), kwargs = {})
#   %div_291 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_783, %where_99), kwargs = {})
#   %mul_1087 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2006, %div_286), kwargs = {})
#   %mul_1088 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2008, %div_287), kwargs = {})
#   %add_784 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1087, %mul_1088), kwargs = {})
#   %mul_1089 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2010, %div_288), kwargs = {})
#   %add_785 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_784, %mul_1089), kwargs = {})
#   %mul_1090 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2012, %div_289), kwargs = {})
#   %add_786 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_785, %mul_1090), kwargs = {})
#   %div_292 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_786, %where_99), kwargs = {})
#   %div_293 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_739, 1680), kwargs = {})
#   %mul_1095 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_293, 2), kwargs = {})
#   %sub_123 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_1095, 1), kwargs = {})
#   %mul_1097 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2022, %sub_123), kwargs = {})
#   %add_790 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_740, 1), kwargs = {})
#   %div_294 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_790, 1760), kwargs = {})
#   %mul_1096 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_294, 2), kwargs = {})
#   %sub_124 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_1096), kwargs = {})
#   %mul_1098 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2024, %sub_124), kwargs = {})
#   %add_791 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1097, %mul_1098), kwargs = {})
#   %convert_element_type_80 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_46, torch.float64), kwargs = {})
#   %mul_1099 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2026, %convert_element_type_80), kwargs = {})
#   %add_792 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_791, %mul_1099), kwargs = {})
#   %full_default_133 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_1100 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2028, %full_default_133), kwargs = {})
#   %add_793 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_792, %mul_1100), kwargs = {})
#   %mul_1109 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2046, %sub_123), kwargs = {})
#   %mul_1110 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2048, %sub_124), kwargs = {})
#   %add_800 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1109, %mul_1110), kwargs = {})
#   %mul_1111 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2050, %convert_element_type_80), kwargs = {})
#   %add_801 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_800, %mul_1111), kwargs = {})
#   %mul_1112 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2052, %full_default_133), kwargs = {})
#   %add_802 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_801, %mul_1112), kwargs = {})
#   %abs_101 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_802,), kwargs = {})
#   %gt_85 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_101, 1e-12), kwargs = {})
#   %full_default_134 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_100 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_85, %add_802, %full_default_134), kwargs = {})
#   %div_295 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_793, %where_100), kwargs = {})
#   %mul_1113 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2054, %div_295), kwargs = {})
#   %mul_1101 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2030, %sub_123), kwargs = {})
#   %mul_1102 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2032, %sub_124), kwargs = {})
#   %add_794 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1101, %mul_1102), kwargs = {})
#   %mul_1103 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2034, %convert_element_type_80), kwargs = {})
#   %add_795 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_794, %mul_1103), kwargs = {})
#   %mul_1104 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2036, %full_default_133), kwargs = {})
#   %add_796 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_795, %mul_1104), kwargs = {})
#   %div_296 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_796, %where_100), kwargs = {})
#   %mul_1114 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2056, %div_296), kwargs = {})
#   %add_803 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1113, %mul_1114), kwargs = {})
#   %mul_1105 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2038, %sub_123), kwargs = {})
#   %mul_1106 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2040, %sub_124), kwargs = {})
#   %add_797 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1105, %mul_1106), kwargs = {})
#   %mul_1107 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2042, %convert_element_type_80), kwargs = {})
#   %add_798 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_797, %mul_1107), kwargs = {})
#   %mul_1108 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2044, %full_default_133), kwargs = {})
#   %add_799 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_798, %mul_1108), kwargs = {})
#   %div_297 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_799, %where_100), kwargs = {})
#   %mul_1115 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2058, %div_297), kwargs = {})
#   %add_804 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_803, %mul_1115), kwargs = {})
#   %div_298 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_802, %where_100), kwargs = {})
#   %mul_1116 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2060, %div_298), kwargs = {})
#   %add_805 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_804, %mul_1116), kwargs = {})
#   %mul_1125 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2078, %div_295), kwargs = {})
#   %mul_1126 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2080, %div_296), kwargs = {})
#   %add_812 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1125, %mul_1126), kwargs = {})
#   %mul_1127 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2082, %div_297), kwargs = {})
#   %add_813 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_812, %mul_1127), kwargs = {})
#   %mul_1128 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2084, %div_298), kwargs = {})
#   %add_814 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_813, %mul_1128), kwargs = {})
#   %abs_102 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_814,), kwargs = {})
#   %gt_86 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_102, 1e-12), kwargs = {})
#   %full_default_135 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_101 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_86, %add_814, %full_default_135), kwargs = {})
#   %div_299 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_805, %where_101), kwargs = {})
#   %mul_1117 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2062, %div_295), kwargs = {})
#   %mul_1118 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2064, %div_296), kwargs = {})
#   %add_806 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1117, %mul_1118), kwargs = {})
#   %mul_1119 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2066, %div_297), kwargs = {})
#   %add_807 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_806, %mul_1119), kwargs = {})
#   %mul_1120 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2068, %div_298), kwargs = {})
#   %add_808 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_807, %mul_1120), kwargs = {})
#   %div_300 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_808, %where_101), kwargs = {})
#   %mul_1121 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2070, %div_295), kwargs = {})
#   %mul_1122 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2072, %div_296), kwargs = {})
#   %add_809 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1121, %mul_1122), kwargs = {})
#   %mul_1123 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2074, %div_297), kwargs = {})
#   %add_810 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_809, %mul_1123), kwargs = {})
#   %mul_1124 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_2076, %div_298), kwargs = {})
#   %add_811 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_810, %mul_1124), kwargs = {})
#   %div_301 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_811, %where_101), kwargs = {})
triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_div_eq_floor_ge_gt_index_le_linalg_vector_norm_lt_maximum_mul_nan_to_num_ne_ones_like_rsub_scalar_tensor_sub_where_10 = async_compile.triton('triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_div_eq_floor_ge_gt_index_le_linalg_vector_norm_lt_maximum_mul_nan_to_num_ne_ones_like_rsub_scalar_tensor_sub_where_10', '''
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
''', device_str='cuda')


# kernel path: /data2/syq/stereo-oidn-seven-comparison-20261022/inductor/5q/c5q2dyt3onbisswg3bylggznroz6uycqjendi3ncjbrqvvsuw34a.py
# Topologically Sorted Source Nodes: [mul_669, add_496, px_1, nan_to_num_6, sub_74, floor_2, bx_1, mul_671, add_497, sub_73, py_1, nan_to_num_7, sub_75, floor_3, by_1, isfinite_19, and__81, gt_51, valid_5, ge_19, and__85, le_11, and__86, projvalid_1, isfinite_24, and__94, gt_60, valid_6, and__98, getitem_768, getitem_769, eq_4, all_18, good_8, getitem_766, getitem_767, sub_90, rough_4, and__113, ix_5, ge_24, lt_17, and__105, iy_5, ge_25, and__106, lt_18, inside_5, and__114, sy_5, sx_5, getitem_770, double_37, x_7, truediv_213, mul_784, sub_94, mul_786, double_38, y_7, truediv_214, mul_785, sub_95, mul_787, add_583, double_39, mul_788, add_584, ones_like_23, mul_789, t_147, mul_798, mul_799, add_592, mul_800, add_593, mul_801, t_150, abs_52, gt_63, where_49, truediv_215, mul_802, mul_790, mul_791, add_586, mul_792, add_587, mul_793, t_148, truediv_216, mul_803, add_595, mul_794, mul_795, add_589, mul_796, add_590, mul_797, t_149, truediv_217, mul_804, add_596, truediv_218, mul_805, t_151, mul_814, mul_815, add_604, mul_816, add_605, mul_817, add_606, abs_53, gt_64, where_50, truediv_219, mul_806, mul_807, add_598, mul_808, add_599, mul_809, t_152, truediv_220, mul_810, mul_811, add_601, mul_812, add_602, mul_813, t_153, truediv_221, add_607, truediv_222, mul_818, sub_96, mul_820, truediv_223, mul_819, sub_97, mul_821, add_608, double_40, mul_822, add_609, ones_like_24, mul_823, t_154, mul_832, mul_833, add_617, mul_834, add_618, mul_835, t_157, abs_54, gt_65, where_51, truediv_224, mul_836, mul_824, mul_825, add_611, mul_826, add_612, mul_827, t_155, truediv_225, mul_837, add_620, mul_828, mul_829, add_614, mul_830, add_615, mul_831, t_156, truediv_226, mul_838, add_621, truediv_227, mul_839, t_158, mul_848, mul_849, add_629, mul_850, add_630, mul_851, add_631, abs_55, gt_66, where_52, truediv_228, mul_840, mul_841, add_623, mul_842, add_624, mul_843, t_159, truediv_229, mul_844, mul_845, add_626, mul_846, add_627, mul_847, t_160, truediv_230, truediv_231, mul_852, sub_99, mul_854, add_632, truediv_232, mul_853, sub_100, mul_855, add_633, double_41, mul_856, add_634, ones_like_25, mul_857, t_161, mul_866, mul_867, add_642, mul_868, add_643, mul_869, t_164, abs_56, gt_67, where_53, truediv_233, mul_870, mul_858, mul_859, add_636, mul_860, add_637, mul_861, t_162, truediv_234, mul_871, add_645, mul_862, mul_863, add_639, mul_864, add_640, mul_865, t_163, truediv_235, mul_872, add_646, truediv_236, mul_873, t_165, mul_882, mul_883, add_654, mul_884, add_655, mul_885, add_656, abs_57, gt_68, where_54, truediv_237, mul_874, mul_875, add_648, mul_876, add_649, mul_877, t_166, truediv_238, mul_878, mul_879, add_651, mul_880, add_652, mul_881, t_167, truediv_239, getitem_870, getitem_871, sub_102, rough_5, and__130, ix_6, ge_28, lt_20, and__122, iy_6, ge_29, and__123, lt_21, inside_6, and__131, sy_6, sx_6, getitem_874, double_42, x_8, truediv_244, mul_890, sub_106, mul_892, double_43, y_8, truediv_245, mul_891, sub_107, mul_893, add_662, double_44, mul_894, add_663, ones_like_26, mul_895, t_168, mul_904, mul_905, add_671, mul_906, add_672, mul_907, t_171, abs_59, gt_72, where_56, truediv_246, mul_908, mul_896, mul_897, add_665, mul_898, add_666, mul_899, t_169, truediv_247, mul_909, add_674, mul_900, mul_901, add_668, mul_902, add_669, mul_903, t_170, truediv_248, mul_910, add_675, truediv_249, mul_911, t_172, mul_920, mul_921, add_683, mul_922, add_684, mul_923, add_685, abs_60, gt_73, where_57, truediv_250, mul_912, mul_913, add_677, mul_914, add_678, mul_915, t_173, truediv_251, mul_916, mul_917, add_680, mul_918, add_681, mul_919, t_174, truediv_252, add_686, truediv_253, mul_924, sub_108, mul_926, truediv_254, mul_925, sub_109, mul_927, add_687, double_45, mul_928, add_688, ones_like_27, mul_929, t_175, mul_938, mul_939, add_696, mul_940, add_697, mul_941, t_178, abs_61, gt_74, where_58, truediv_255, mul_942, mul_930, mul_931, add_690, mul_932, add_691, mul_933, t_176, truediv_256, mul_943, add_699, mul_934, mul_935, add_693, mul_936, add_694, mul_937, t_177, truediv_257, mul_944, add_700, truediv_258, mul_945, t_179, mul_954, mul_955, add_708, mul_956, add_709, mul_957, add_710, abs_62, gt_75, where_59, truediv_259, mul_946, mul_947, add_702, mul_948, add_703, mul_949, t_180, truediv_260, mul_950, mul_951, add_705, mul_952, add_706, mul_953, t_181, truediv_261, truediv_262, mul_958, sub_111, mul_960, add_711, truediv_263, mul_959, sub_112, mul_961, add_712, double_46, mul_962, add_713, ones_like_28, mul_963, t_182, mul_972, mul_973, add_721, mul_974, add_722, mul_975, t_185, abs_63, gt_76, where_60, truediv_264, mul_976, mul_964, mul_965, add_715, mul_966, add_716, mul_967, t_183, truediv_265, mul_977, add_724, mul_968, mul_969, add_718, mul_970, add_719, mul_971, t_184, truediv_266, mul_978, add_725, truediv_267, mul_979, t_186, mul_988, mul_989, add_733, mul_990, add_734, mul_991, add_735, abs_64, gt_77, where_61, truediv_268, mul_980, mul_981, add_727, mul_982, add_728, mul_983, t_187, truediv_269, mul_984, mul_985, add_730, mul_986, add_731, mul_987, t_188, truediv_270], Original ATen: [aten.mul, aten.add, aten.nan_to_num, aten.sub, aten.floor, aten._to_copy, aten.rsub, aten.eq, aten.abs, aten.ne, aten.bitwise_and, aten.gt, aten.ge, aten.le, aten.index, aten.all, aten.lt, aten.clamp, aten.div, aten.ones_like, aten.scalar_tensor, aten.where]
# Source node to ATen node mapping:
#   abs_52 => abs_77
#   abs_53 => abs_78
#   abs_54 => abs_79
#   abs_55 => abs_80
#   abs_56 => abs_81
#   abs_57 => abs_82
#   abs_59 => abs_87
#   abs_60 => abs_88
#   abs_61 => abs_89
#   abs_62 => abs_90
#   abs_63 => abs_91
#   abs_64 => abs_92
#   add_496 => add_496
#   add_497 => add_497
#   add_583 => add_583
#   add_584 => add_584
#   add_586 => add_586
#   add_587 => add_587
#   add_589 => add_589
#   add_590 => add_590
#   add_592 => add_592
#   add_593 => add_593
#   add_595 => add_595
#   add_596 => add_596
#   add_598 => add_598
#   add_599 => add_599
#   add_601 => add_601
#   add_602 => add_602
#   add_604 => add_604
#   add_605 => add_605
#   add_606 => add_606
#   add_607 => add_607
#   add_608 => add_608
#   add_609 => add_609
#   add_611 => add_611
#   add_612 => add_612
#   add_614 => add_614
#   add_615 => add_615
#   add_617 => add_617
#   add_618 => add_618
#   add_620 => add_620
#   add_621 => add_621
#   add_623 => add_623
#   add_624 => add_624
#   add_626 => add_626
#   add_627 => add_627
#   add_629 => add_629
#   add_630 => add_630
#   add_631 => add_631
#   add_632 => add_632
#   add_633 => add_633
#   add_634 => add_634
#   add_636 => add_636
#   add_637 => add_637
#   add_639 => add_639
#   add_640 => add_640
#   add_642 => add_642
#   add_643 => add_643
#   add_645 => add_645
#   add_646 => add_646
#   add_648 => add_648
#   add_649 => add_649
#   add_651 => add_651
#   add_652 => add_652
#   add_654 => add_654
#   add_655 => add_655
#   add_656 => add_656
#   add_662 => add_662
#   add_663 => add_663
#   add_665 => add_665
#   add_666 => add_666
#   add_668 => add_668
#   add_669 => add_669
#   add_671 => add_671
#   add_672 => add_672
#   add_674 => add_674
#   add_675 => add_675
#   add_677 => add_677
#   add_678 => add_678
#   add_680 => add_680
#   add_681 => add_681
#   add_683 => add_683
#   add_684 => add_684
#   add_685 => add_685
#   add_686 => add_686
#   add_687 => add_687
#   add_688 => add_688
#   add_690 => add_690
#   add_691 => add_691
#   add_693 => add_693
#   add_694 => add_694
#   add_696 => add_696
#   add_697 => add_697
#   add_699 => add_699
#   add_700 => add_700
#   add_702 => add_702
#   add_703 => add_703
#   add_705 => add_705
#   add_706 => add_706
#   add_708 => add_708
#   add_709 => add_709
#   add_710 => add_710
#   add_711 => add_711
#   add_712 => add_712
#   add_713 => add_713
#   add_715 => add_715
#   add_716 => add_716
#   add_718 => add_718
#   add_719 => add_719
#   add_721 => add_721
#   add_722 => add_722
#   add_724 => add_724
#   add_725 => add_725
#   add_727 => add_727
#   add_728 => add_728
#   add_730 => add_730
#   add_731 => add_731
#   add_733 => add_733
#   add_734 => add_734
#   add_735 => add_735
#   all_18 => any_18, logical_not_34, logical_not_35
#   and__105 => bitwise_and_105
#   and__106 => bitwise_and_106
#   and__113 => bitwise_and_113
#   and__114 => bitwise_and_114
#   and__122 => bitwise_and_122
#   and__123 => bitwise_and_123
#   and__130 => bitwise_and_130
#   and__131 => bitwise_and_131
#   and__81 => bitwise_and_81
#   and__85 => bitwise_and_85
#   and__86 => bitwise_and_86
#   and__94 => bitwise_and_94
#   and__98 => bitwise_and_98
#   bx_1 => convert_element_type_50
#   by_1 => convert_element_type_51
#   double_37 => convert_element_type_60
#   double_38 => convert_element_type_61
#   double_39 => convert_element_type_62
#   double_40 => convert_element_type_63
#   double_41 => convert_element_type_64
#   double_42 => convert_element_type_68
#   double_43 => convert_element_type_69
#   double_44 => convert_element_type_70
#   double_45 => convert_element_type_71
#   double_46 => convert_element_type_72
#   eq_4 => eq_45
#   floor_2 => floor_2
#   floor_3 => floor_3
#   ge_19 => ge_19
#   ge_24 => ge_24
#   ge_25 => ge_25
#   ge_28 => ge_28
#   ge_29 => ge_29
#   getitem_766 => index_30
#   getitem_767 => index_31
#   getitem_768 => index_32
#   getitem_769 => index_33
#   getitem_770 => index_34
#   getitem_870 => index_36
#   getitem_871 => index_37
#   getitem_874 => index_40
#   good_8 => bitwise_and_99
#   gt_51 => gt_51
#   gt_60 => gt_60
#   gt_63 => gt_63
#   gt_64 => gt_64
#   gt_65 => gt_65
#   gt_66 => gt_66
#   gt_67 => gt_67
#   gt_68 => gt_68
#   gt_72 => gt_72
#   gt_73 => gt_73
#   gt_74 => gt_74
#   gt_75 => gt_75
#   gt_76 => gt_76
#   gt_77 => gt_77
#   inside_5 => bitwise_and_107
#   inside_6 => bitwise_and_124
#   isfinite_19 => abs_62, eq_35, mul_672, ne_19
#   isfinite_24 => abs_75, eq_44, mul_804, ne_24
#   ix_5 => add_579
#   ix_6 => add_658
#   iy_5 => add_580
#   iy_6 => add_659
#   le_11 => le_11
#   lt_17 => lt_17
#   lt_18 => lt_18
#   lt_20 => lt_20
#   lt_21 => lt_21
#   mul_669 => mul_691
#   mul_671 => mul_693
#   mul_784 => mul_809
#   mul_785 => mul_810
#   mul_786 => mul_811
#   mul_787 => mul_812
#   mul_788 => mul_813
#   mul_789 => mul_814
#   mul_790 => mul_815
#   mul_791 => mul_816
#   mul_792 => mul_817
#   mul_793 => mul_818
#   mul_794 => mul_819
#   mul_795 => mul_820
#   mul_796 => mul_821
#   mul_797 => mul_822
#   mul_798 => mul_823
#   mul_799 => mul_824
#   mul_800 => mul_825
#   mul_801 => mul_826
#   mul_802 => mul_827
#   mul_803 => mul_828
#   mul_804 => mul_829
#   mul_805 => mul_830
#   mul_806 => mul_831
#   mul_807 => mul_832
#   mul_808 => mul_833
#   mul_809 => mul_834
#   mul_810 => mul_835
#   mul_811 => mul_836
#   mul_812 => mul_837
#   mul_813 => mul_838
#   mul_814 => mul_839
#   mul_815 => mul_840
#   mul_816 => mul_841
#   mul_817 => mul_842
#   mul_818 => mul_843
#   mul_819 => mul_844
#   mul_820 => mul_845
#   mul_821 => mul_846
#   mul_822 => mul_847
#   mul_823 => mul_848
#   mul_824 => mul_849
#   mul_825 => mul_850
#   mul_826 => mul_851
#   mul_827 => mul_852
#   mul_828 => mul_853
#   mul_829 => mul_854
#   mul_830 => mul_855
#   mul_831 => mul_856
#   mul_832 => mul_857
#   mul_833 => mul_858
#   mul_834 => mul_859
#   mul_835 => mul_860
#   mul_836 => mul_861
#   mul_837 => mul_862
#   mul_838 => mul_863
#   mul_839 => mul_864
#   mul_840 => mul_865
#   mul_841 => mul_866
#   mul_842 => mul_867
#   mul_843 => mul_868
#   mul_844 => mul_869
#   mul_845 => mul_870
#   mul_846 => mul_871
#   mul_847 => mul_872
#   mul_848 => mul_873
#   mul_849 => mul_874
#   mul_850 => mul_875
#   mul_851 => mul_876
#   mul_852 => mul_877
#   mul_853 => mul_878
#   mul_854 => mul_879
#   mul_855 => mul_880
#   mul_856 => mul_881
#   mul_857 => mul_882
#   mul_858 => mul_883
#   mul_859 => mul_884
#   mul_860 => mul_885
#   mul_861 => mul_886
#   mul_862 => mul_887
#   mul_863 => mul_888
#   mul_864 => mul_889
#   mul_865 => mul_890
#   mul_866 => mul_891
#   mul_867 => mul_892
#   mul_868 => mul_893
#   mul_869 => mul_894
#   mul_870 => mul_895
#   mul_871 => mul_896
#   mul_872 => mul_897
#   mul_873 => mul_898
#   mul_874 => mul_899
#   mul_875 => mul_900
#   mul_876 => mul_901
#   mul_877 => mul_902
#   mul_878 => mul_903
#   mul_879 => mul_904
#   mul_880 => mul_905
#   mul_881 => mul_906
#   mul_882 => mul_907
#   mul_883 => mul_908
#   mul_884 => mul_909
#   mul_885 => mul_910
#   mul_890 => mul_918
#   mul_891 => mul_919
#   mul_892 => mul_920
#   mul_893 => mul_921
#   mul_894 => mul_922
#   mul_895 => mul_923
#   mul_896 => mul_924
#   mul_897 => mul_925
#   mul_898 => mul_926
#   mul_899 => mul_927
#   mul_900 => mul_928
#   mul_901 => mul_929
#   mul_902 => mul_930
#   mul_903 => mul_931
#   mul_904 => mul_932
#   mul_905 => mul_933
#   mul_906 => mul_934
#   mul_907 => mul_935
#   mul_908 => mul_936
#   mul_909 => mul_937
#   mul_910 => mul_938
#   mul_911 => mul_939
#   mul_912 => mul_940
#   mul_913 => mul_941
#   mul_914 => mul_942
#   mul_915 => mul_943
#   mul_916 => mul_944
#   mul_917 => mul_945
#   mul_918 => mul_946
#   mul_919 => mul_947
#   mul_920 => mul_948
#   mul_921 => mul_949
#   mul_922 => mul_950
#   mul_923 => mul_951
#   mul_924 => mul_952
#   mul_925 => mul_953
#   mul_926 => mul_954
#   mul_927 => mul_955
#   mul_928 => mul_956
#   mul_929 => mul_957
#   mul_930 => mul_958
#   mul_931 => mul_959
#   mul_932 => mul_960
#   mul_933 => mul_961
#   mul_934 => mul_962
#   mul_935 => mul_963
#   mul_936 => mul_964
#   mul_937 => mul_965
#   mul_938 => mul_966
#   mul_939 => mul_967
#   mul_940 => mul_968
#   mul_941 => mul_969
#   mul_942 => mul_970
#   mul_943 => mul_971
#   mul_944 => mul_972
#   mul_945 => mul_973
#   mul_946 => mul_974
#   mul_947 => mul_975
#   mul_948 => mul_976
#   mul_949 => mul_977
#   mul_950 => mul_978
#   mul_951 => mul_979
#   mul_952 => mul_980
#   mul_953 => mul_981
#   mul_954 => mul_982
#   mul_955 => mul_983
#   mul_956 => mul_984
#   mul_957 => mul_985
#   mul_958 => mul_986
#   mul_959 => mul_987
#   mul_960 => mul_988
#   mul_961 => mul_989
#   mul_962 => mul_990
#   mul_963 => mul_991
#   mul_964 => mul_992
#   mul_965 => mul_993
#   mul_966 => mul_994
#   mul_967 => mul_995
#   mul_968 => mul_996
#   mul_969 => mul_997
#   mul_970 => mul_998
#   mul_971 => mul_999
#   mul_972 => mul_1000
#   mul_973 => mul_1001
#   mul_974 => mul_1002
#   mul_975 => mul_1003
#   mul_976 => mul_1004
#   mul_977 => mul_1005
#   mul_978 => mul_1006
#   mul_979 => mul_1007
#   mul_980 => mul_1008
#   mul_981 => mul_1009
#   mul_982 => mul_1010
#   mul_983 => mul_1011
#   mul_984 => mul_1012
#   mul_985 => mul_1013
#   mul_986 => mul_1014
#   mul_987 => mul_1015
#   mul_988 => mul_1016
#   mul_989 => mul_1017
#   mul_990 => mul_1018
#   mul_991 => mul_1019
#   nan_to_num_6 => eq_38, eq_39, full_default_81, full_default_82, full_default_83, isnan_6, where_60, where_61, where_62
#   nan_to_num_7 => eq_40, eq_41, full_default_84, full_default_85, full_default_86, isnan_7, where_63, where_64, where_65
#   ones_like_23 => full_default_101
#   ones_like_24 => full_default_104
#   ones_like_25 => full_default_107
#   ones_like_26 => full_default_114
#   ones_like_27 => full_default_117
#   ones_like_28 => full_default_120
#   projvalid_1 => bitwise_and_87
#   px_1 => mul_692
#   py_1 => mul_694
#   rough_4 => abs_76
#   rough_5 => abs_86
#   sub_100 => sub_100
#   sub_102 => sub_102
#   sub_106 => sub_106
#   sub_107 => sub_107
#   sub_108 => sub_108
#   sub_109 => sub_109
#   sub_111 => sub_111
#   sub_112 => sub_112
#   sub_73 => sub_73
#   sub_74 => sub_74
#   sub_75 => sub_75
#   sub_90 => sub_90
#   sub_94 => sub_94
#   sub_95 => sub_95
#   sub_96 => sub_96
#   sub_97 => sub_97
#   sub_99 => sub_99
#   sx_5 => clamp_max_25, clamp_min_34
#   sx_6 => clamp_max_30, clamp_min_40
#   sy_5 => clamp_max_26, clamp_min_35
#   sy_6 => clamp_max_31, clamp_min_41
#   t_147 => add_585
#   t_148 => add_588
#   t_149 => add_591
#   t_150 => add_594
#   t_151 => add_597
#   t_152 => add_600
#   t_153 => add_603
#   t_154 => add_610
#   t_155 => add_613
#   t_156 => add_616
#   t_157 => add_619
#   t_158 => add_622
#   t_159 => add_625
#   t_160 => add_628
#   t_161 => add_635
#   t_162 => add_638
#   t_163 => add_641
#   t_164 => add_644
#   t_165 => add_647
#   t_166 => add_650
#   t_167 => add_653
#   t_168 => add_664
#   t_169 => add_667
#   t_170 => add_670
#   t_171 => add_673
#   t_172 => add_676
#   t_173 => add_679
#   t_174 => add_682
#   t_175 => add_689
#   t_176 => add_692
#   t_177 => add_695
#   t_178 => add_698
#   t_179 => add_701
#   t_180 => add_704
#   t_181 => add_707
#   t_182 => add_714
#   t_183 => add_717
#   t_184 => add_720
#   t_185 => add_723
#   t_186 => add_726
#   t_187 => add_729
#   t_188 => add_732
#   truediv_213 => div_213
#   truediv_214 => div_214
#   truediv_215 => div_215
#   truediv_216 => div_216
#   truediv_217 => div_217
#   truediv_218 => div_218
#   truediv_219 => div_219
#   truediv_220 => div_220
#   truediv_221 => div_221
#   truediv_222 => div_222
#   truediv_223 => div_223
#   truediv_224 => div_224
#   truediv_225 => div_225
#   truediv_226 => div_226
#   truediv_227 => div_227
#   truediv_228 => div_228
#   truediv_229 => div_229
#   truediv_230 => div_230
#   truediv_231 => div_231
#   truediv_232 => div_232
#   truediv_233 => div_233
#   truediv_234 => div_234
#   truediv_235 => div_235
#   truediv_236 => div_236
#   truediv_237 => div_237
#   truediv_238 => div_238
#   truediv_239 => div_239
#   truediv_244 => div_244
#   truediv_245 => div_245
#   truediv_246 => div_246
#   truediv_247 => div_247
#   truediv_248 => div_248
#   truediv_249 => div_249
#   truediv_250 => div_250
#   truediv_251 => div_251
#   truediv_252 => div_252
#   truediv_253 => div_253
#   truediv_254 => div_254
#   truediv_255 => div_255
#   truediv_256 => div_256
#   truediv_257 => div_257
#   truediv_258 => div_258
#   truediv_259 => div_259
#   truediv_260 => div_260
#   truediv_261 => div_261
#   truediv_262 => div_262
#   truediv_263 => div_263
#   truediv_264 => div_264
#   truediv_265 => div_265
#   truediv_266 => div_266
#   truediv_267 => div_267
#   truediv_268 => div_268
#   truediv_269 => div_269
#   truediv_270 => div_270
#   valid_5 => bitwise_and_82
#   valid_6 => bitwise_and_95
#   where_49 => full_default_102, where_76
#   where_50 => full_default_103, where_77
#   where_51 => full_default_105, where_78
#   where_52 => full_default_106, where_79
#   where_53 => full_default_108, where_80
#   where_54 => full_default_109, where_81
#   where_56 => full_default_115, where_86
#   where_57 => full_default_116, where_87
#   where_58 => full_default_118, where_88
#   where_59 => full_default_119, where_89
#   where_60 => full_default_121, where_90
#   where_61 => full_default_122, where_91
#   x_7 => add_581
#   x_8 => add_660
#   y_7 => add_582
#   y_8 => add_661
# Graph fragment:
#   %mul_691 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1277, 0.5), kwargs = {})
#   %add_496 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_691, 0.5), kwargs = {})
#   %mul_692 : [num_users=5] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_496, 1680), kwargs = {})
#   %eq_39 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_692, inf), kwargs = {})
#   %full_default_83 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_38 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_692, -inf), kwargs = {})
#   %full_default_82 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan_6 : [num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%mul_692,), kwargs = {})
#   %full_default_81 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_60 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan_6, %full_default_81, %mul_692), kwargs = {})
#   %where_61 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_38, %full_default_82, %where_60), kwargs = {})
#   %where_62 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_39, %full_default_83, %where_61), kwargs = {})
#   %sub_74 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_62, 0.5), kwargs = {})
#   %floor_2 : [num_users=1] = call_function[target=torch.ops.aten.floor.default](args = (%sub_74,), kwargs = {})
#   %convert_element_type_50 : [num_users=5] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%floor_2, torch.int64), kwargs = {})
#   %mul_693 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1278, 0.5), kwargs = {})
#   %add_497 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_693, 0.5), kwargs = {})
#   %sub_73 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %add_497), kwargs = {})
#   %mul_694 : [num_users=5] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_73, 1760), kwargs = {})
#   %eq_41 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_694, inf), kwargs = {})
#   %full_default_86 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %eq_40 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%mul_694, -inf), kwargs = {})
#   %full_default_85 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %isnan_7 : [num_users=1] = call_function[target=torch.ops.aten.isnan.default](args = (%mul_694,), kwargs = {})
#   %full_default_84 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -1000000000.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_63 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%isnan_7, %full_default_84, %mul_694), kwargs = {})
#   %where_64 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_40, %full_default_85, %where_63), kwargs = {})
#   %where_65 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_41, %full_default_86, %where_64), kwargs = {})
#   %sub_75 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%where_65, 0.5), kwargs = {})
#   %floor_3 : [num_users=1] = call_function[target=torch.ops.aten.floor.default](args = (%sub_75,), kwargs = {})
#   %convert_element_type_51 : [num_users=5] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%floor_3, torch.int64), kwargs = {})
#   %eq_35 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%maximum_5, %maximum_5), kwargs = {})
#   %abs_62 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%maximum_5,), kwargs = {})
#   %ne_19 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_62, inf), kwargs = {})
#   %mul_672 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_35, %ne_19), kwargs = {})
#   %bitwise_and_81 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_80, %mul_672), kwargs = {})
#   %gt_51 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%maximum_5, 1e-10), kwargs = {})
#   %bitwise_and_82 : [num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_81, %gt_51), kwargs = {})
#   %ge_19 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%select_1275, 0), kwargs = {})
#   %bitwise_and_85 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_84, %ge_19), kwargs = {})
#   %le_11 : [num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%select_1276, 1), kwargs = {})
#   %bitwise_and_86 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_85, %le_11), kwargs = {})
#   %bitwise_and_87 : [num_users=4] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_86, %logical_not_31), kwargs = {})
#   %eq_44 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%maximum_6, %maximum_6), kwargs = {})
#   %abs_75 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%maximum_6,), kwargs = {})
#   %ne_24 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_75, inf), kwargs = {})
#   %mul_804 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_44, %ne_24), kwargs = {})
#   %bitwise_and_94 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_93, %mul_804), kwargs = {})
#   %gt_60 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%maximum_6, 1e-10), kwargs = {})
#   %bitwise_and_95 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_94, %gt_60), kwargs = {})
#   %bitwise_and_98 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_97, %bitwise_and_95), kwargs = {})
#   %index_32 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1481, [None, %clamp_max_21, %clamp_max_20]), kwargs = {})
#   %index_33 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1482, [None, %arg1_1, %arg2_1]), kwargs = {})
#   %eq_45 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_32, %index_33), kwargs = {})
#   %logical_not_34 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%eq_45,), kwargs = {})
#   %any_18 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_34, 0), kwargs = {})
#   %logical_not_35 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_18,), kwargs = {})
#   %bitwise_and_99 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_98, %logical_not_35), kwargs = {})
#   %index_30 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1478, [%clamp_max_21, %clamp_max_20]), kwargs = {})
#   %index_31 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1480, [%arg1_1, %arg2_1]), kwargs = {})
#   %sub_90 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_30, %index_31), kwargs = {})
#   %abs_76 : [num_users=2] = call_function[target=torch.ops.aten.abs.default](args = (%sub_90,), kwargs = {})
#   %bitwise_and_113 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_82, %bitwise_and_87), kwargs = {})
#   %add_579 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_50, 1), kwargs = {})
#   %ge_24 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%add_579, 0), kwargs = {})
#   %lt_17 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%add_579, 1680), kwargs = {})
#   %bitwise_and_105 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge_24, %lt_17), kwargs = {})
#   %add_580 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_51, 0), kwargs = {})
#   %ge_25 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%add_580, 0), kwargs = {})
#   %bitwise_and_106 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_105, %ge_25), kwargs = {})
#   %lt_18 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%add_580, 1760), kwargs = {})
#   %bitwise_and_107 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_106, %lt_18), kwargs = {})
#   %bitwise_and_114 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_113, %bitwise_and_107), kwargs = {})
#   %clamp_min_35 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_580, 0), kwargs = {})
#   %clamp_max_26 : [num_users=5] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_35, 1759), kwargs = {})
#   %clamp_min_34 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_579, 0), kwargs = {})
#   %clamp_max_25 : [num_users=5] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_34, 1679), kwargs = {})
#   %index_34 : [num_users=7] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1484, [%clamp_max_26, %clamp_max_25]), kwargs = {})
#   %convert_element_type_60 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%clamp_max_25, torch.float64), kwargs = {})
#   %add_581 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_60, 0.5), kwargs = {})
#   %div_213 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_581, 1680), kwargs = {})
#   %mul_809 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_213, 2), kwargs = {})
#   %sub_94 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_809, 1), kwargs = {})
#   %mul_811 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1488, %sub_94), kwargs = {})
#   %convert_element_type_61 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%clamp_max_26, torch.float64), kwargs = {})
#   %add_582 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_61, 0.5), kwargs = {})
#   %div_214 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_582, 1760), kwargs = {})
#   %mul_810 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_214, 2), kwargs = {})
#   %sub_95 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_810), kwargs = {})
#   %mul_812 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1490, %sub_95), kwargs = {})
#   %add_583 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_811, %mul_812), kwargs = {})
#   %convert_element_type_62 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_34, torch.float64), kwargs = {})
#   %mul_813 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1492, %convert_element_type_62), kwargs = {})
#   %add_584 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_583, %mul_813), kwargs = {})
#   %full_default_101 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_814 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1494, %full_default_101), kwargs = {})
#   %add_585 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_584, %mul_814), kwargs = {})
#   %mul_823 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1512, %sub_94), kwargs = {})
#   %mul_824 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1514, %sub_95), kwargs = {})
#   %add_592 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_823, %mul_824), kwargs = {})
#   %mul_825 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1516, %convert_element_type_62), kwargs = {})
#   %add_593 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_592, %mul_825), kwargs = {})
#   %mul_826 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1518, %full_default_101), kwargs = {})
#   %add_594 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_593, %mul_826), kwargs = {})
#   %abs_77 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_594,), kwargs = {})
#   %gt_63 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_77, 1e-12), kwargs = {})
#   %full_default_102 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_76 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_63, %add_594, %full_default_102), kwargs = {})
#   %div_215 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_585, %where_76), kwargs = {})
#   %mul_827 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1520, %div_215), kwargs = {})
#   %mul_815 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1496, %sub_94), kwargs = {})
#   %mul_816 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1498, %sub_95), kwargs = {})
#   %add_586 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_815, %mul_816), kwargs = {})
#   %mul_817 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1500, %convert_element_type_62), kwargs = {})
#   %add_587 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_586, %mul_817), kwargs = {})
#   %mul_818 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1502, %full_default_101), kwargs = {})
#   %add_588 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_587, %mul_818), kwargs = {})
#   %div_216 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_588, %where_76), kwargs = {})
#   %mul_828 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1522, %div_216), kwargs = {})
#   %add_595 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_827, %mul_828), kwargs = {})
#   %mul_819 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1504, %sub_94), kwargs = {})
#   %mul_820 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1506, %sub_95), kwargs = {})
#   %add_589 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_819, %mul_820), kwargs = {})
#   %mul_821 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1508, %convert_element_type_62), kwargs = {})
#   %add_590 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_589, %mul_821), kwargs = {})
#   %mul_822 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1510, %full_default_101), kwargs = {})
#   %add_591 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_590, %mul_822), kwargs = {})
#   %div_217 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_591, %where_76), kwargs = {})
#   %mul_829 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1524, %div_217), kwargs = {})
#   %add_596 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_595, %mul_829), kwargs = {})
#   %div_218 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_594, %where_76), kwargs = {})
#   %mul_830 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1526, %div_218), kwargs = {})
#   %add_597 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_596, %mul_830), kwargs = {})
#   %mul_839 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1544, %div_215), kwargs = {})
#   %mul_840 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1546, %div_216), kwargs = {})
#   %add_604 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_839, %mul_840), kwargs = {})
#   %mul_841 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1548, %div_217), kwargs = {})
#   %add_605 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_604, %mul_841), kwargs = {})
#   %mul_842 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1550, %div_218), kwargs = {})
#   %add_606 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_605, %mul_842), kwargs = {})
#   %abs_78 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_606,), kwargs = {})
#   %gt_64 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_78, 1e-12), kwargs = {})
#   %full_default_103 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_77 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_64, %add_606, %full_default_103), kwargs = {})
#   %div_219 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_597, %where_77), kwargs = {})
#   %mul_831 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1528, %div_215), kwargs = {})
#   %mul_832 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1530, %div_216), kwargs = {})
#   %add_598 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_831, %mul_832), kwargs = {})
#   %mul_833 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1532, %div_217), kwargs = {})
#   %add_599 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_598, %mul_833), kwargs = {})
#   %mul_834 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1534, %div_218), kwargs = {})
#   %add_600 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_599, %mul_834), kwargs = {})
#   %div_220 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_600, %where_77), kwargs = {})
#   %mul_835 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1536, %div_215), kwargs = {})
#   %mul_836 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1538, %div_216), kwargs = {})
#   %add_601 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_835, %mul_836), kwargs = {})
#   %mul_837 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1540, %div_217), kwargs = {})
#   %add_602 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_601, %mul_837), kwargs = {})
#   %mul_838 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1542, %div_218), kwargs = {})
#   %add_603 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_602, %mul_838), kwargs = {})
#   %div_221 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_603, %where_77), kwargs = {})
#   %add_607 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_581, 1), kwargs = {})
#   %div_222 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_607, 1680), kwargs = {})
#   %mul_843 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_222, 2), kwargs = {})
#   %sub_96 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_843, 1), kwargs = {})
#   %mul_845 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1552, %sub_96), kwargs = {})
#   %div_223 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_582, 1760), kwargs = {})
#   %mul_844 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_223, 2), kwargs = {})
#   %sub_97 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_844), kwargs = {})
#   %mul_846 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1554, %sub_97), kwargs = {})
#   %add_608 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_845, %mul_846), kwargs = {})
#   %convert_element_type_63 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_34, torch.float64), kwargs = {})
#   %mul_847 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1556, %convert_element_type_63), kwargs = {})
#   %add_609 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_608, %mul_847), kwargs = {})
#   %full_default_104 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_848 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1558, %full_default_104), kwargs = {})
#   %add_610 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_609, %mul_848), kwargs = {})
#   %mul_857 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1576, %sub_96), kwargs = {})
#   %mul_858 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1578, %sub_97), kwargs = {})
#   %add_617 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_857, %mul_858), kwargs = {})
#   %mul_859 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1580, %convert_element_type_63), kwargs = {})
#   %add_618 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_617, %mul_859), kwargs = {})
#   %mul_860 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1582, %full_default_104), kwargs = {})
#   %add_619 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_618, %mul_860), kwargs = {})
#   %abs_79 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_619,), kwargs = {})
#   %gt_65 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_79, 1e-12), kwargs = {})
#   %full_default_105 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_78 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_65, %add_619, %full_default_105), kwargs = {})
#   %div_224 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_610, %where_78), kwargs = {})
#   %mul_861 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1584, %div_224), kwargs = {})
#   %mul_849 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1560, %sub_96), kwargs = {})
#   %mul_850 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1562, %sub_97), kwargs = {})
#   %add_611 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_849, %mul_850), kwargs = {})
#   %mul_851 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1564, %convert_element_type_63), kwargs = {})
#   %add_612 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_611, %mul_851), kwargs = {})
#   %mul_852 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1566, %full_default_104), kwargs = {})
#   %add_613 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_612, %mul_852), kwargs = {})
#   %div_225 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_613, %where_78), kwargs = {})
#   %mul_862 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1586, %div_225), kwargs = {})
#   %add_620 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_861, %mul_862), kwargs = {})
#   %mul_853 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1568, %sub_96), kwargs = {})
#   %mul_854 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1570, %sub_97), kwargs = {})
#   %add_614 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_853, %mul_854), kwargs = {})
#   %mul_855 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1572, %convert_element_type_63), kwargs = {})
#   %add_615 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_614, %mul_855), kwargs = {})
#   %mul_856 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1574, %full_default_104), kwargs = {})
#   %add_616 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_615, %mul_856), kwargs = {})
#   %div_226 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_616, %where_78), kwargs = {})
#   %mul_863 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1588, %div_226), kwargs = {})
#   %add_621 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_620, %mul_863), kwargs = {})
#   %div_227 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_619, %where_78), kwargs = {})
#   %mul_864 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1590, %div_227), kwargs = {})
#   %add_622 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_621, %mul_864), kwargs = {})
#   %mul_873 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1608, %div_224), kwargs = {})
#   %mul_874 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1610, %div_225), kwargs = {})
#   %add_629 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_873, %mul_874), kwargs = {})
#   %mul_875 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1612, %div_226), kwargs = {})
#   %add_630 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_629, %mul_875), kwargs = {})
#   %mul_876 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1614, %div_227), kwargs = {})
#   %add_631 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_630, %mul_876), kwargs = {})
#   %abs_80 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_631,), kwargs = {})
#   %gt_66 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_80, 1e-12), kwargs = {})
#   %full_default_106 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_79 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_66, %add_631, %full_default_106), kwargs = {})
#   %div_228 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_622, %where_79), kwargs = {})
#   %mul_865 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1592, %div_224), kwargs = {})
#   %mul_866 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1594, %div_225), kwargs = {})
#   %add_623 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_865, %mul_866), kwargs = {})
#   %mul_867 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1596, %div_226), kwargs = {})
#   %add_624 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_623, %mul_867), kwargs = {})
#   %mul_868 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1598, %div_227), kwargs = {})
#   %add_625 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_624, %mul_868), kwargs = {})
#   %div_229 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_625, %where_79), kwargs = {})
#   %mul_869 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1600, %div_224), kwargs = {})
#   %mul_870 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1602, %div_225), kwargs = {})
#   %add_626 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_869, %mul_870), kwargs = {})
#   %mul_871 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1604, %div_226), kwargs = {})
#   %add_627 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_626, %mul_871), kwargs = {})
#   %mul_872 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1606, %div_227), kwargs = {})
#   %add_628 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_627, %mul_872), kwargs = {})
#   %div_230 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_628, %where_79), kwargs = {})
#   %div_231 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_581, 1680), kwargs = {})
#   %mul_877 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_231, 2), kwargs = {})
#   %sub_99 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_877, 1), kwargs = {})
#   %mul_879 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1616, %sub_99), kwargs = {})
#   %add_632 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_582, 1), kwargs = {})
#   %div_232 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_632, 1760), kwargs = {})
#   %mul_878 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_232, 2), kwargs = {})
#   %sub_100 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_878), kwargs = {})
#   %mul_880 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1618, %sub_100), kwargs = {})
#   %add_633 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_879, %mul_880), kwargs = {})
#   %convert_element_type_64 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_34, torch.float64), kwargs = {})
#   %mul_881 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1620, %convert_element_type_64), kwargs = {})
#   %add_634 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_633, %mul_881), kwargs = {})
#   %full_default_107 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_882 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1622, %full_default_107), kwargs = {})
#   %add_635 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_634, %mul_882), kwargs = {})
#   %mul_891 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1640, %sub_99), kwargs = {})
#   %mul_892 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1642, %sub_100), kwargs = {})
#   %add_642 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_891, %mul_892), kwargs = {})
#   %mul_893 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1644, %convert_element_type_64), kwargs = {})
#   %add_643 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_642, %mul_893), kwargs = {})
#   %mul_894 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1646, %full_default_107), kwargs = {})
#   %add_644 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_643, %mul_894), kwargs = {})
#   %abs_81 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_644,), kwargs = {})
#   %gt_67 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_81, 1e-12), kwargs = {})
#   %full_default_108 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_80 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_67, %add_644, %full_default_108), kwargs = {})
#   %div_233 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_635, %where_80), kwargs = {})
#   %mul_895 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1648, %div_233), kwargs = {})
#   %mul_883 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1624, %sub_99), kwargs = {})
#   %mul_884 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1626, %sub_100), kwargs = {})
#   %add_636 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_883, %mul_884), kwargs = {})
#   %mul_885 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1628, %convert_element_type_64), kwargs = {})
#   %add_637 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_636, %mul_885), kwargs = {})
#   %mul_886 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1630, %full_default_107), kwargs = {})
#   %add_638 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_637, %mul_886), kwargs = {})
#   %div_234 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_638, %where_80), kwargs = {})
#   %mul_896 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1650, %div_234), kwargs = {})
#   %add_645 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_895, %mul_896), kwargs = {})
#   %mul_887 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1632, %sub_99), kwargs = {})
#   %mul_888 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1634, %sub_100), kwargs = {})
#   %add_639 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_887, %mul_888), kwargs = {})
#   %mul_889 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1636, %convert_element_type_64), kwargs = {})
#   %add_640 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_639, %mul_889), kwargs = {})
#   %mul_890 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1638, %full_default_107), kwargs = {})
#   %add_641 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_640, %mul_890), kwargs = {})
#   %div_235 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_641, %where_80), kwargs = {})
#   %mul_897 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1652, %div_235), kwargs = {})
#   %add_646 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_645, %mul_897), kwargs = {})
#   %div_236 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_644, %where_80), kwargs = {})
#   %mul_898 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1654, %div_236), kwargs = {})
#   %add_647 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_646, %mul_898), kwargs = {})
#   %mul_907 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1672, %div_233), kwargs = {})
#   %mul_908 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1674, %div_234), kwargs = {})
#   %add_654 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_907, %mul_908), kwargs = {})
#   %mul_909 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1676, %div_235), kwargs = {})
#   %add_655 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_654, %mul_909), kwargs = {})
#   %mul_910 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1678, %div_236), kwargs = {})
#   %add_656 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_655, %mul_910), kwargs = {})
#   %abs_82 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_656,), kwargs = {})
#   %gt_68 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_82, 1e-12), kwargs = {})
#   %full_default_109 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_81 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_68, %add_656, %full_default_109), kwargs = {})
#   %div_237 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_647, %where_81), kwargs = {})
#   %mul_899 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1656, %div_233), kwargs = {})
#   %mul_900 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1658, %div_234), kwargs = {})
#   %add_648 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_899, %mul_900), kwargs = {})
#   %mul_901 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1660, %div_235), kwargs = {})
#   %add_649 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_648, %mul_901), kwargs = {})
#   %mul_902 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1662, %div_236), kwargs = {})
#   %add_650 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_649, %mul_902), kwargs = {})
#   %div_238 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_650, %where_81), kwargs = {})
#   %mul_903 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1664, %div_233), kwargs = {})
#   %mul_904 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1666, %div_234), kwargs = {})
#   %add_651 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_903, %mul_904), kwargs = {})
#   %mul_905 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1668, %div_235), kwargs = {})
#   %add_652 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_651, %mul_905), kwargs = {})
#   %mul_906 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1670, %div_236), kwargs = {})
#   %add_653 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_652, %mul_906), kwargs = {})
#   %div_239 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_653, %where_81), kwargs = {})
#   %index_36 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1681, [%clamp_max_26, %clamp_max_25]), kwargs = {})
#   %index_37 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1683, [%arg1_1, %arg2_1]), kwargs = {})
#   %sub_102 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_36, %index_37), kwargs = {})
#   %abs_86 : [num_users=2] = call_function[target=torch.ops.aten.abs.default](args = (%sub_102,), kwargs = {})
#   %bitwise_and_130 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_82, %bitwise_and_87), kwargs = {})
#   %add_658 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_50, 0), kwargs = {})
#   %ge_28 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%add_658, 0), kwargs = {})
#   %lt_20 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%add_658, 1680), kwargs = {})
#   %bitwise_and_122 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%ge_28, %lt_20), kwargs = {})
#   %add_659 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_51, 1), kwargs = {})
#   %ge_29 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%add_659, 0), kwargs = {})
#   %bitwise_and_123 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_122, %ge_29), kwargs = {})
#   %lt_21 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%add_659, 1760), kwargs = {})
#   %bitwise_and_124 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_123, %lt_21), kwargs = {})
#   %bitwise_and_131 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_130, %bitwise_and_124), kwargs = {})
#   %clamp_min_41 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_659, 0), kwargs = {})
#   %clamp_max_31 : [num_users=5] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_41, 1759), kwargs = {})
#   %clamp_min_40 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_658, 0), kwargs = {})
#   %clamp_max_30 : [num_users=5] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_40, 1679), kwargs = {})
#   %index_40 : [num_users=7] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1687, [%clamp_max_31, %clamp_max_30]), kwargs = {})
#   %convert_element_type_68 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%clamp_max_30, torch.float64), kwargs = {})
#   %add_660 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_68, 0.5), kwargs = {})
#   %div_244 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_660, 1680), kwargs = {})
#   %mul_918 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_244, 2), kwargs = {})
#   %sub_106 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_918, 1), kwargs = {})
#   %mul_920 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1691, %sub_106), kwargs = {})
#   %convert_element_type_69 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%clamp_max_31, torch.float64), kwargs = {})
#   %add_661 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_69, 0.5), kwargs = {})
#   %div_245 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_661, 1760), kwargs = {})
#   %mul_919 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_245, 2), kwargs = {})
#   %sub_107 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_919), kwargs = {})
#   %mul_921 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1693, %sub_107), kwargs = {})
#   %add_662 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_920, %mul_921), kwargs = {})
#   %convert_element_type_70 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_40, torch.float64), kwargs = {})
#   %mul_922 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1695, %convert_element_type_70), kwargs = {})
#   %add_663 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_662, %mul_922), kwargs = {})
#   %full_default_114 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_923 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1697, %full_default_114), kwargs = {})
#   %add_664 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_663, %mul_923), kwargs = {})
#   %mul_932 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1715, %sub_106), kwargs = {})
#   %mul_933 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1717, %sub_107), kwargs = {})
#   %add_671 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_932, %mul_933), kwargs = {})
#   %mul_934 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1719, %convert_element_type_70), kwargs = {})
#   %add_672 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_671, %mul_934), kwargs = {})
#   %mul_935 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1721, %full_default_114), kwargs = {})
#   %add_673 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_672, %mul_935), kwargs = {})
#   %abs_87 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_673,), kwargs = {})
#   %gt_72 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_87, 1e-12), kwargs = {})
#   %full_default_115 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_86 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_72, %add_673, %full_default_115), kwargs = {})
#   %div_246 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_664, %where_86), kwargs = {})
#   %mul_936 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1723, %div_246), kwargs = {})
#   %mul_924 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1699, %sub_106), kwargs = {})
#   %mul_925 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1701, %sub_107), kwargs = {})
#   %add_665 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_924, %mul_925), kwargs = {})
#   %mul_926 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1703, %convert_element_type_70), kwargs = {})
#   %add_666 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_665, %mul_926), kwargs = {})
#   %mul_927 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1705, %full_default_114), kwargs = {})
#   %add_667 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_666, %mul_927), kwargs = {})
#   %div_247 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_667, %where_86), kwargs = {})
#   %mul_937 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1725, %div_247), kwargs = {})
#   %add_674 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_936, %mul_937), kwargs = {})
#   %mul_928 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1707, %sub_106), kwargs = {})
#   %mul_929 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1709, %sub_107), kwargs = {})
#   %add_668 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_928, %mul_929), kwargs = {})
#   %mul_930 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1711, %convert_element_type_70), kwargs = {})
#   %add_669 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_668, %mul_930), kwargs = {})
#   %mul_931 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1713, %full_default_114), kwargs = {})
#   %add_670 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_669, %mul_931), kwargs = {})
#   %div_248 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_670, %where_86), kwargs = {})
#   %mul_938 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1727, %div_248), kwargs = {})
#   %add_675 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_674, %mul_938), kwargs = {})
#   %div_249 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_673, %where_86), kwargs = {})
#   %mul_939 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1729, %div_249), kwargs = {})
#   %add_676 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_675, %mul_939), kwargs = {})
#   %mul_948 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1747, %div_246), kwargs = {})
#   %mul_949 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1749, %div_247), kwargs = {})
#   %add_683 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_948, %mul_949), kwargs = {})
#   %mul_950 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1751, %div_248), kwargs = {})
#   %add_684 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_683, %mul_950), kwargs = {})
#   %mul_951 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1753, %div_249), kwargs = {})
#   %add_685 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_684, %mul_951), kwargs = {})
#   %abs_88 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_685,), kwargs = {})
#   %gt_73 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_88, 1e-12), kwargs = {})
#   %full_default_116 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_87 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_73, %add_685, %full_default_116), kwargs = {})
#   %div_250 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_676, %where_87), kwargs = {})
#   %mul_940 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1731, %div_246), kwargs = {})
#   %mul_941 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1733, %div_247), kwargs = {})
#   %add_677 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_940, %mul_941), kwargs = {})
#   %mul_942 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1735, %div_248), kwargs = {})
#   %add_678 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_677, %mul_942), kwargs = {})
#   %mul_943 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1737, %div_249), kwargs = {})
#   %add_679 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_678, %mul_943), kwargs = {})
#   %div_251 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_679, %where_87), kwargs = {})
#   %mul_944 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1739, %div_246), kwargs = {})
#   %mul_945 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1741, %div_247), kwargs = {})
#   %add_680 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_944, %mul_945), kwargs = {})
#   %mul_946 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1743, %div_248), kwargs = {})
#   %add_681 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_680, %mul_946), kwargs = {})
#   %mul_947 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1745, %div_249), kwargs = {})
#   %add_682 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_681, %mul_947), kwargs = {})
#   %div_252 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_682, %where_87), kwargs = {})
#   %add_686 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_660, 1), kwargs = {})
#   %div_253 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_686, 1680), kwargs = {})
#   %mul_952 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_253, 2), kwargs = {})
#   %sub_108 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_952, 1), kwargs = {})
#   %mul_954 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1755, %sub_108), kwargs = {})
#   %div_254 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_661, 1760), kwargs = {})
#   %mul_953 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_254, 2), kwargs = {})
#   %sub_109 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_953), kwargs = {})
#   %mul_955 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1757, %sub_109), kwargs = {})
#   %add_687 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_954, %mul_955), kwargs = {})
#   %convert_element_type_71 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_40, torch.float64), kwargs = {})
#   %mul_956 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1759, %convert_element_type_71), kwargs = {})
#   %add_688 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_687, %mul_956), kwargs = {})
#   %full_default_117 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_957 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1761, %full_default_117), kwargs = {})
#   %add_689 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_688, %mul_957), kwargs = {})
#   %mul_966 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1779, %sub_108), kwargs = {})
#   %mul_967 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1781, %sub_109), kwargs = {})
#   %add_696 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_966, %mul_967), kwargs = {})
#   %mul_968 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1783, %convert_element_type_71), kwargs = {})
#   %add_697 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_696, %mul_968), kwargs = {})
#   %mul_969 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1785, %full_default_117), kwargs = {})
#   %add_698 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_697, %mul_969), kwargs = {})
#   %abs_89 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_698,), kwargs = {})
#   %gt_74 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_89, 1e-12), kwargs = {})
#   %full_default_118 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_88 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_74, %add_698, %full_default_118), kwargs = {})
#   %div_255 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_689, %where_88), kwargs = {})
#   %mul_970 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1787, %div_255), kwargs = {})
#   %mul_958 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1763, %sub_108), kwargs = {})
#   %mul_959 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1765, %sub_109), kwargs = {})
#   %add_690 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_958, %mul_959), kwargs = {})
#   %mul_960 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1767, %convert_element_type_71), kwargs = {})
#   %add_691 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_690, %mul_960), kwargs = {})
#   %mul_961 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1769, %full_default_117), kwargs = {})
#   %add_692 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_691, %mul_961), kwargs = {})
#   %div_256 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_692, %where_88), kwargs = {})
#   %mul_971 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1789, %div_256), kwargs = {})
#   %add_699 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_970, %mul_971), kwargs = {})
#   %mul_962 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1771, %sub_108), kwargs = {})
#   %mul_963 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1773, %sub_109), kwargs = {})
#   %add_693 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_962, %mul_963), kwargs = {})
#   %mul_964 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1775, %convert_element_type_71), kwargs = {})
#   %add_694 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_693, %mul_964), kwargs = {})
#   %mul_965 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1777, %full_default_117), kwargs = {})
#   %add_695 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_694, %mul_965), kwargs = {})
#   %div_257 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_695, %where_88), kwargs = {})
#   %mul_972 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1791, %div_257), kwargs = {})
#   %add_700 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_699, %mul_972), kwargs = {})
#   %div_258 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_698, %where_88), kwargs = {})
#   %mul_973 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1793, %div_258), kwargs = {})
#   %add_701 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_700, %mul_973), kwargs = {})
#   %mul_982 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1811, %div_255), kwargs = {})
#   %mul_983 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1813, %div_256), kwargs = {})
#   %add_708 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_982, %mul_983), kwargs = {})
#   %mul_984 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1815, %div_257), kwargs = {})
#   %add_709 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_708, %mul_984), kwargs = {})
#   %mul_985 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1817, %div_258), kwargs = {})
#   %add_710 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_709, %mul_985), kwargs = {})
#   %abs_90 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_710,), kwargs = {})
#   %gt_75 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_90, 1e-12), kwargs = {})
#   %full_default_119 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_89 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_75, %add_710, %full_default_119), kwargs = {})
#   %div_259 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_701, %where_89), kwargs = {})
#   %mul_974 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1795, %div_255), kwargs = {})
#   %mul_975 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1797, %div_256), kwargs = {})
#   %add_702 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_974, %mul_975), kwargs = {})
#   %mul_976 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1799, %div_257), kwargs = {})
#   %add_703 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_702, %mul_976), kwargs = {})
#   %mul_977 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1801, %div_258), kwargs = {})
#   %add_704 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_703, %mul_977), kwargs = {})
#   %div_260 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_704, %where_89), kwargs = {})
#   %mul_978 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1803, %div_255), kwargs = {})
#   %mul_979 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1805, %div_256), kwargs = {})
#   %add_705 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_978, %mul_979), kwargs = {})
#   %mul_980 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1807, %div_257), kwargs = {})
#   %add_706 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_705, %mul_980), kwargs = {})
#   %mul_981 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1809, %div_258), kwargs = {})
#   %add_707 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_706, %mul_981), kwargs = {})
#   %div_261 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_707, %where_89), kwargs = {})
#   %div_262 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_660, 1680), kwargs = {})
#   %mul_986 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_262, 2), kwargs = {})
#   %sub_111 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_986, 1), kwargs = {})
#   %mul_988 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1819, %sub_111), kwargs = {})
#   %add_711 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_661, 1), kwargs = {})
#   %div_263 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_711, 1760), kwargs = {})
#   %mul_987 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_263, 2), kwargs = {})
#   %sub_112 : [num_users=4] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %mul_987), kwargs = {})
#   %mul_989 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1821, %sub_112), kwargs = {})
#   %add_712 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_988, %mul_989), kwargs = {})
#   %convert_element_type_72 : [num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%index_40, torch.float64), kwargs = {})
#   %mul_990 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1823, %convert_element_type_72), kwargs = {})
#   %add_713 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_712, %mul_990), kwargs = {})
#   %full_default_120 : [num_users=4] = call_function[target=torch.ops.aten.full.default](args = ([440, 420], 1), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_991 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1825, %full_default_120), kwargs = {})
#   %add_714 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_713, %mul_991), kwargs = {})
#   %mul_1000 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1843, %sub_111), kwargs = {})
#   %mul_1001 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1845, %sub_112), kwargs = {})
#   %add_721 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1000, %mul_1001), kwargs = {})
#   %mul_1002 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1847, %convert_element_type_72), kwargs = {})
#   %add_722 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_721, %mul_1002), kwargs = {})
#   %mul_1003 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1849, %full_default_120), kwargs = {})
#   %add_723 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_722, %mul_1003), kwargs = {})
#   %abs_91 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_723,), kwargs = {})
#   %gt_76 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_91, 1e-12), kwargs = {})
#   %full_default_121 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_90 : [num_users=4] = call_function[target=torch.ops.aten.where.self](args = (%gt_76, %add_723, %full_default_121), kwargs = {})
#   %div_264 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_714, %where_90), kwargs = {})
#   %mul_1004 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1851, %div_264), kwargs = {})
#   %mul_992 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1827, %sub_111), kwargs = {})
#   %mul_993 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1829, %sub_112), kwargs = {})
#   %add_715 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_992, %mul_993), kwargs = {})
#   %mul_994 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1831, %convert_element_type_72), kwargs = {})
#   %add_716 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_715, %mul_994), kwargs = {})
#   %mul_995 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1833, %full_default_120), kwargs = {})
#   %add_717 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_716, %mul_995), kwargs = {})
#   %div_265 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_717, %where_90), kwargs = {})
#   %mul_1005 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1853, %div_265), kwargs = {})
#   %add_724 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1004, %mul_1005), kwargs = {})
#   %mul_996 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1835, %sub_111), kwargs = {})
#   %mul_997 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1837, %sub_112), kwargs = {})
#   %add_718 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_996, %mul_997), kwargs = {})
#   %mul_998 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1839, %convert_element_type_72), kwargs = {})
#   %add_719 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_718, %mul_998), kwargs = {})
#   %mul_999 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1841, %full_default_120), kwargs = {})
#   %add_720 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_719, %mul_999), kwargs = {})
#   %div_266 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_720, %where_90), kwargs = {})
#   %mul_1006 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1855, %div_266), kwargs = {})
#   %add_725 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_724, %mul_1006), kwargs = {})
#   %div_267 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_723, %where_90), kwargs = {})
#   %mul_1007 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1857, %div_267), kwargs = {})
#   %add_726 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_725, %mul_1007), kwargs = {})
#   %mul_1016 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1875, %div_264), kwargs = {})
#   %mul_1017 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1877, %div_265), kwargs = {})
#   %add_733 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1016, %mul_1017), kwargs = {})
#   %mul_1018 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1879, %div_266), kwargs = {})
#   %add_734 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_733, %mul_1018), kwargs = {})
#   %mul_1019 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1881, %div_267), kwargs = {})
#   %add_735 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_734, %mul_1019), kwargs = {})
#   %abs_92 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%add_735,), kwargs = {})
#   %gt_77 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%abs_92, 1e-12), kwargs = {})
#   %full_default_122 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 1.0), kwargs = {dtype: torch.float64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_91 : [num_users=3] = call_function[target=torch.ops.aten.where.self](args = (%gt_77, %add_735, %full_default_122), kwargs = {})
#   %div_268 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_726, %where_91), kwargs = {})
#   %mul_1008 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1859, %div_264), kwargs = {})
#   %mul_1009 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1861, %div_265), kwargs = {})
#   %add_727 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1008, %mul_1009), kwargs = {})
#   %mul_1010 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1863, %div_266), kwargs = {})
#   %add_728 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_727, %mul_1010), kwargs = {})
#   %mul_1011 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1865, %div_267), kwargs = {})
#   %add_729 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_728, %mul_1011), kwargs = {})
#   %div_269 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_729, %where_91), kwargs = {})
#   %mul_1012 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1867, %div_264), kwargs = {})
#   %mul_1013 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1869, %div_265), kwargs = {})
#   %add_730 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1012, %mul_1013), kwargs = {})
#   %mul_1014 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1871, %div_266), kwargs = {})
#   %add_731 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_730, %mul_1014), kwargs = {})
#   %mul_1015 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_1873, %div_267), kwargs = {})
#   %add_732 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_731, %mul_1015), kwargs = {})
#   %div_270 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_732, %where_91), kwargs = {})
triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_div_eq_floor_ge_gt_index_le_lt_mul_nan_to_num_ne_ones_like_rsub_scalar_tensor_sub_where_11 = async_compile.triton('triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_div_eq_floor_ge_gt_index_le_lt_mul_nan_to_num_ne_ones_like_rsub_scalar_tensor_sub_where_11', '''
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
''', device_str='cuda')


# kernel path: /data2/syq/stereo-oidn-seven-comparison-20261022/inductor/md/cmdgeafkekmz42i4i4uqaonvxyhf5a6yffwbddor47emlc7aoqsi.py
# Topologically Sorted Source Nodes: [tw_1, tn_2, tnlen_1, gt_61, and__100, sn_8, snlen_4, gt_62, and__101, clamp_min_6, tn_3, clamp_min_8, sn_9, mul_780, dot_4, ge_23, and__102, le_12, and__103, tf_1, mul_673, tolerance_1, le_13, good_9, sub_92, truediv_210, clamp_22, truediv_211, sub_93, clamp_23, mul_781, neg_4, truediv_212, exp_4, quality_4, where_48, getitem_770, isfinite_25, ge_26, and__108, lt_19, and__109, isfinite_26, all_19, and__110, sub_98, norm_26, sub_101, norm_27, fp_7, isfinite_27, and__111, gt_69, valid_7, and__115, getitem_872, getitem_873, eq_5, all_20, good_10, gt_70, and__117, sn_10, snlen_5, gt_71, and__118, clamp_min_9, sn_11, mul_886, dot_5, ge_27, and__119, le_14, and__120, sw_5, sub_103, delta_5, le_15, good_11, sub_104, truediv_241, clamp_27, truediv_242, sub_105, clamp_28, mul_887, neg_5, truediv_243, exp_5, quality_5, where_55, getitem_874, isfinite_28, ge_30, and__125, lt_22, and__126, isfinite_29, all_21, and__127, sub_110, norm_30, sub_113, norm_31, fp_8, isfinite_30, and__128, gt_78, valid_8, and__132, getitem_976, getitem_977, eq_6, all_22, good_12, gt_79, and__134, sn_12, snlen_6, gt_80, and__135, clamp_min_10, sn_13, mul_992, dot_6, ge_31, and__136, getitem_974, getitem_975, sub_114, rough_6, le_16, and__137, sw_6, sub_115, delta_6, le_17, good_13, sub_116, truediv_272, clamp_32, truediv_273, sub_117, clamp_33, mul_993, neg_6, truediv_274, exp_6, quality_6, where_62, getitem_978, isfinite_31, ge_34, and__142, lt_25, and__143, isfinite_32, all_23, and__144, sub_122, norm_34, sub_125, norm_35, fp_9, isfinite_33, and__145, gt_87, valid_9, and__149, getitem_1080, getitem_1081, eq_7, all_24, good_14, gt_88, and__151, sn_14, snlen_7, gt_89, and__152, clamp_min_11, sn_15, mul_1098, dot_7, ge_35, and__153, getitem_1078, getitem_1079, sub_126, rough_7, le_18, and__154, sw_7, sub_127, delta_7, le_19, good_15, sub_128, truediv_303, clamp_37, truediv_304, sub_129, clamp_38, mul_1099, neg_7, truediv_305, exp_7, quality_7, where_69], Original ATen: [aten._to_copy, aten.index, aten.linalg_vector_norm, aten.gt, aten.bitwise_and, aten.clamp_min, aten.div, aten.mul, aten.sum, aten.ge, aten.le, aten.sub, aten.clamp, aten.rsub, aten.neg, aten.exp, aten.scalar_tensor, aten.where, aten.eq, aten.abs, aten.ne, aten.lt, aten.all, aten.maximum]
# Source node to ATen node mapping:
#   all_19 => any_19, logical_not_36, logical_not_37
#   all_20 => any_20, logical_not_38, logical_not_39
#   all_21 => any_21, logical_not_40, logical_not_41
#   all_22 => any_22, logical_not_42, logical_not_43
#   all_23 => any_23, logical_not_44, logical_not_45
#   all_24 => any_24, logical_not_46, logical_not_47
#   and__100 => bitwise_and_100
#   and__101 => bitwise_and_101
#   and__102 => bitwise_and_102
#   and__103 => bitwise_and_103
#   and__108 => bitwise_and_108
#   and__109 => bitwise_and_109
#   and__110 => bitwise_and_110
#   and__111 => bitwise_and_111
#   and__115 => bitwise_and_115
#   and__117 => bitwise_and_117
#   and__118 => bitwise_and_118
#   and__119 => bitwise_and_119
#   and__120 => bitwise_and_120
#   and__125 => bitwise_and_125
#   and__126 => bitwise_and_126
#   and__127 => bitwise_and_127
#   and__128 => bitwise_and_128
#   and__132 => bitwise_and_132
#   and__134 => bitwise_and_134
#   and__135 => bitwise_and_135
#   and__136 => bitwise_and_136
#   and__137 => bitwise_and_137
#   and__142 => bitwise_and_142
#   and__143 => bitwise_and_143
#   and__144 => bitwise_and_144
#   and__145 => bitwise_and_145
#   and__149 => bitwise_and_149
#   and__151 => bitwise_and_151
#   and__152 => bitwise_and_152
#   and__153 => bitwise_and_153
#   and__154 => bitwise_and_154
#   clamp_22 => clamp_max_22, clamp_min_31
#   clamp_23 => clamp_max_23, clamp_min_32
#   clamp_27 => clamp_max_27, clamp_min_37
#   clamp_28 => clamp_max_28, clamp_min_38
#   clamp_32 => clamp_max_32, clamp_min_43
#   clamp_33 => clamp_max_33, clamp_min_44
#   clamp_37 => clamp_max_37, clamp_min_49
#   clamp_38 => clamp_max_38, clamp_min_50
#   clamp_min_10 => clamp_min_42
#   clamp_min_11 => clamp_min_48
#   clamp_min_6 => clamp_min_26
#   clamp_min_8 => clamp_min_30
#   clamp_min_9 => clamp_min_36
#   delta_5 => pow_59, pow_60, sum_36
#   delta_6 => pow_67, pow_68, sum_41
#   delta_7 => pow_75, pow_76, sum_46
#   dot_4 => sum_30
#   dot_5 => sum_35
#   dot_6 => sum_40
#   dot_7 => sum_45
#   eq_5 => eq_51
#   eq_6 => eq_57
#   eq_7 => eq_63
#   exp_4 => exp_4
#   exp_5 => exp_5
#   exp_6 => exp_6
#   exp_7 => exp_7
#   fp_7 => maximum_7
#   fp_8 => maximum_8
#   fp_9 => maximum_9
#   ge_23 => ge_23
#   ge_26 => ge_26
#   ge_27 => ge_27
#   ge_30 => ge_30
#   ge_31 => ge_31
#   ge_34 => ge_34
#   ge_35 => ge_35
#   getitem_1078 => index_48
#   getitem_1079 => index_49
#   getitem_1080 => index_50
#   getitem_1081 => index_51
#   getitem_770 => index_34
#   getitem_872 => index_38
#   getitem_873 => index_39
#   getitem_874 => index_40
#   getitem_974 => index_42
#   getitem_975 => index_43
#   getitem_976 => index_44
#   getitem_977 => index_45
#   getitem_978 => index_46
#   good_10 => bitwise_and_116
#   good_11 => bitwise_and_121
#   good_12 => bitwise_and_133
#   good_13 => bitwise_and_138
#   good_14 => bitwise_and_150
#   good_15 => bitwise_and_155
#   good_9 => bitwise_and_104
#   gt_61 => gt_61
#   gt_62 => gt_62
#   gt_69 => gt_69
#   gt_70 => gt_70
#   gt_71 => gt_71
#   gt_78 => gt_78
#   gt_79 => gt_79
#   gt_80 => gt_80
#   gt_87 => gt_87
#   gt_88 => gt_88
#   gt_89 => gt_89
#   isfinite_25 => abs_83, eq_48, mul_911, ne_25
#   isfinite_26 => abs_84, eq_49, mul_912, ne_26
#   isfinite_27 => abs_85, eq_50, mul_913, ne_27
#   isfinite_28 => abs_93, eq_54, mul_1020, ne_28
#   isfinite_29 => abs_94, eq_55, mul_1021, ne_29
#   isfinite_30 => abs_95, eq_56, mul_1022, ne_30
#   isfinite_31 => abs_103, eq_60, mul_1129, ne_31
#   isfinite_32 => abs_104, eq_61, mul_1130, ne_32
#   isfinite_33 => abs_105, eq_62, mul_1131, ne_33
#   le_12 => le_12
#   le_13 => le_13
#   le_14 => le_14
#   le_15 => le_15
#   le_16 => le_16
#   le_17 => le_17
#   le_18 => le_18
#   le_19 => le_19
#   lt_19 => lt_19
#   lt_22 => lt_22
#   lt_25 => lt_25
#   mul_1098 => mul_1132
#   mul_1099 => mul_1133
#   mul_673 => mul_695
#   mul_780 => mul_805
#   mul_781 => mul_806
#   mul_886 => mul_914
#   mul_887 => mul_915
#   mul_992 => mul_1023
#   mul_993 => mul_1024
#   neg_4 => neg_4
#   neg_5 => neg_5
#   neg_6 => neg_6
#   neg_7 => neg_7
#   norm_26 => pow_53, pow_54, sum_32
#   norm_27 => pow_55, pow_56, sum_33
#   norm_30 => pow_61, pow_62, sum_37
#   norm_31 => pow_63, pow_64, sum_38
#   norm_34 => pow_69, pow_70, sum_42
#   norm_35 => pow_71, pow_72, sum_43
#   quality_4 => mul_807
#   quality_5 => mul_916
#   quality_6 => mul_1025
#   quality_7 => mul_1134
#   rough_6 => abs_96
#   rough_7 => abs_106
#   sn_10 => index_35
#   sn_11 => div_240
#   sn_12 => index_41
#   sn_13 => div_271
#   sn_14 => index_47
#   sn_15 => div_302
#   sn_8 => index_29
#   sn_9 => div_209
#   snlen_4 => pow_49, pow_50, sum_29
#   snlen_5 => pow_57, pow_58, sum_34
#   snlen_6 => pow_65, pow_66, sum_39
#   snlen_7 => pow_73, pow_74, sum_44
#   sub_101 => sub_101
#   sub_103 => sub_103
#   sub_104 => sub_104
#   sub_105 => sub_105
#   sub_110 => sub_110
#   sub_113 => sub_113
#   sub_114 => sub_114
#   sub_115 => sub_115
#   sub_116 => sub_116
#   sub_117 => sub_117
#   sub_122 => sub_122
#   sub_125 => sub_125
#   sub_126 => sub_126
#   sub_127 => sub_127
#   sub_128 => sub_128
#   sub_129 => sub_129
#   sub_92 => sub_92
#   sub_93 => sub_93
#   sub_98 => sub_98
#   sw_5 => convert_element_type_65
#   sw_6 => convert_element_type_73
#   sw_7 => convert_element_type_81
#   tf_1 => convert_element_type_48
#   tn_2 => index_27
#   tn_3 => div_181
#   tnlen_1 => pow_43, pow_44, sum_26
#   tolerance_1 => clamp_min_27
#   truediv_210 => div_210
#   truediv_211 => div_211
#   truediv_212 => div_212
#   truediv_241 => div_241
#   truediv_242 => div_242
#   truediv_243 => div_243
#   truediv_272 => div_272
#   truediv_273 => div_273
#   truediv_274 => div_274
#   truediv_303 => div_303
#   truediv_304 => div_304
#   truediv_305 => div_305
#   tw_1 => convert_element_type_47
#   valid_7 => bitwise_and_112
#   valid_8 => bitwise_and_129
#   valid_9 => bitwise_and_146
#   where_48 => full_default_100, where_75
#   where_55 => full_default_113, where_85
#   where_62 => full_default_126, where_95
#   where_69 => full_default_139, where_105
# Graph fragment:
#   %convert_element_type_47 : [num_users=7] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_17, torch.float32), kwargs = {})
#   %index_27 : [num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1279, [None, %arg1_1, %arg2_1]), kwargs = {})
#   %pow_43 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%index_27, 2), kwargs = {})
#   %sum_26 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_43, [0]), kwargs = {})
#   %pow_44 : [num_users=5] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_26, 0.5), kwargs = {})
#   %gt_61 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%pow_44, 1e-08), kwargs = {})
#   %bitwise_and_100 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_99, %gt_61), kwargs = {})
#   %index_29 : [num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1476, [None, %clamp_max_21, %clamp_max_20]), kwargs = {})
#   %pow_49 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%index_29, 2), kwargs = {})
#   %sum_29 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_49, [0]), kwargs = {})
#   %pow_50 : [num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_29, 0.5), kwargs = {})
#   %gt_62 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%pow_50, 1e-08), kwargs = {})
#   %bitwise_and_101 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_100, %gt_62), kwargs = {})
#   %clamp_min_26 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%pow_44, 1e-12), kwargs = {})
#   %div_181 : [num_users=4] = call_function[target=torch.ops.aten.div.Tensor](args = (%index_27, %clamp_min_26), kwargs = {})
#   %clamp_min_30 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%pow_50, 1e-12), kwargs = {})
#   %div_209 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%index_29, %clamp_min_30), kwargs = {})
#   %mul_805 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_181, %div_209), kwargs = {})
#   %sum_30 : [num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_805, [0]), kwargs = {})
#   %ge_23 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%sum_30, 0.95), kwargs = {})
#   %bitwise_and_102 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_101, %ge_23), kwargs = {})
#   %le_12 : [num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_76, 0.1), kwargs = {})
#   %bitwise_and_103 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_102, %le_12), kwargs = {})
#   %convert_element_type_48 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%maximum_5, torch.float32), kwargs = {})
#   %mul_695 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_48, 1.5), kwargs = {})
#   %clamp_min_27 : [num_users=8] = call_function[target=torch.ops.aten.clamp_min.default](args = (%mul_695, 1e-08), kwargs = {})
#   %le_13 : [num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%pow_52, %clamp_min_27), kwargs = {})
#   %bitwise_and_104 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_103, %le_13), kwargs = {})
#   %sub_92 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sum_30, 0.95), kwargs = {})
#   %div_210 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_92, 0.05), kwargs = {})
#   %clamp_min_31 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_210, 0), kwargs = {})
#   %clamp_max_22 : [num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_31, 1), kwargs = {})
#   %div_211 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%abs_76, 0.1), kwargs = {})
#   %sub_93 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %div_211), kwargs = {})
#   %clamp_min_32 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_93, 0), kwargs = {})
#   %clamp_max_23 : [num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_32, 1), kwargs = {})
#   %mul_806 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_max_22, %clamp_max_23), kwargs = {})
#   %neg_4 : [num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%pow_52,), kwargs = {})
#   %div_212 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg_4, %clamp_min_27), kwargs = {})
#   %exp_4 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%div_212,), kwargs = {})
#   %mul_807 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_806, %exp_4), kwargs = {})
#   %full_default_100 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_75 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_104, %mul_807, %full_default_100), kwargs = {})
#   %index_34 : [num_users=7] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1484, [%clamp_max_26, %clamp_max_25]), kwargs = {})
#   %eq_48 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_34, %index_34), kwargs = {})
#   %abs_83 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%index_34,), kwargs = {})
#   %ne_25 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_83, inf), kwargs = {})
#   %mul_911 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_48, %ne_25), kwargs = {})
#   %ge_26 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%index_34, 0), kwargs = {})
#   %bitwise_and_108 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%mul_911, %ge_26), kwargs = {})
#   %lt_19 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%index_34, 1), kwargs = {})
#   %bitwise_and_109 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_108, %lt_19), kwargs = {})
#   %eq_49 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%view_25, %view_25), kwargs = {})
#   %abs_84 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%view_25,), kwargs = {})
#   %ne_26 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_84, inf), kwargs = {})
#   %mul_912 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_49, %ne_26), kwargs = {})
#   %logical_not_36 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_912,), kwargs = {})
#   %any_19 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_36, 0), kwargs = {})
#   %logical_not_37 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_19,), kwargs = {})
#   %bitwise_and_110 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_109, %logical_not_37), kwargs = {})
#   %sub_98 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_26, %view_25), kwargs = {})
#   %pow_53 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_98, 2), kwargs = {})
#   %sum_32 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_53, [0]), kwargs = {})
#   %pow_54 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_32, 0.5), kwargs = {})
#   %sub_101 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_27, %view_25), kwargs = {})
#   %pow_55 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_101, 2), kwargs = {})
#   %sum_33 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_55, [0]), kwargs = {})
#   %pow_56 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_33, 0.5), kwargs = {})
#   %maximum_7 : [num_users=3] = call_function[target=torch.ops.aten.maximum.default](args = (%pow_54, %pow_56), kwargs = {})
#   %eq_50 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%maximum_7, %maximum_7), kwargs = {})
#   %abs_85 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%maximum_7,), kwargs = {})
#   %ne_27 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_85, inf), kwargs = {})
#   %mul_913 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_50, %ne_27), kwargs = {})
#   %bitwise_and_111 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_110, %mul_913), kwargs = {})
#   %gt_69 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%maximum_7, 1e-10), kwargs = {})
#   %bitwise_and_112 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_111, %gt_69), kwargs = {})
#   %bitwise_and_115 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_114, %bitwise_and_112), kwargs = {})
#   %index_38 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1684, [None, %clamp_max_26, %clamp_max_25]), kwargs = {})
#   %index_39 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1685, [None, %arg1_1, %arg2_1]), kwargs = {})
#   %eq_51 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_38, %index_39), kwargs = {})
#   %logical_not_38 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%eq_51,), kwargs = {})
#   %any_20 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_38, 0), kwargs = {})
#   %logical_not_39 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_20,), kwargs = {})
#   %bitwise_and_116 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_115, %logical_not_39), kwargs = {})
#   %gt_70 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%pow_44, 1e-08), kwargs = {})
#   %bitwise_and_117 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_116, %gt_70), kwargs = {})
#   %index_35 : [num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1679, [None, %clamp_max_26, %clamp_max_25]), kwargs = {})
#   %pow_57 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%index_35, 2), kwargs = {})
#   %sum_34 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_57, [0]), kwargs = {})
#   %pow_58 : [num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_34, 0.5), kwargs = {})
#   %gt_71 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%pow_58, 1e-08), kwargs = {})
#   %bitwise_and_118 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_117, %gt_71), kwargs = {})
#   %clamp_min_36 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%pow_58, 1e-12), kwargs = {})
#   %div_240 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%index_35, %clamp_min_36), kwargs = {})
#   %mul_914 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_181, %div_240), kwargs = {})
#   %sum_35 : [num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_914, [0]), kwargs = {})
#   %ge_27 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%sum_35, 0.95), kwargs = {})
#   %bitwise_and_119 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_118, %ge_27), kwargs = {})
#   %le_14 : [num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_86, 0.1), kwargs = {})
#   %bitwise_and_120 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_119, %le_14), kwargs = {})
#   %convert_element_type_65 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_25, torch.float32), kwargs = {})
#   %sub_103 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type_65, %convert_element_type_47), kwargs = {})
#   %pow_59 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_103, 2), kwargs = {})
#   %sum_36 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_59, [0]), kwargs = {})
#   %pow_60 : [num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_36, 0.5), kwargs = {})
#   %le_15 : [num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%pow_60, %clamp_min_27), kwargs = {})
#   %bitwise_and_121 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_120, %le_15), kwargs = {})
#   %sub_104 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sum_35, 0.95), kwargs = {})
#   %div_241 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_104, 0.05), kwargs = {})
#   %clamp_min_37 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_241, 0), kwargs = {})
#   %clamp_max_27 : [num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_37, 1), kwargs = {})
#   %div_242 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%abs_86, 0.1), kwargs = {})
#   %sub_105 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %div_242), kwargs = {})
#   %clamp_min_38 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_105, 0), kwargs = {})
#   %clamp_max_28 : [num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_38, 1), kwargs = {})
#   %mul_915 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_max_27, %clamp_max_28), kwargs = {})
#   %neg_5 : [num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%pow_60,), kwargs = {})
#   %div_243 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg_5, %clamp_min_27), kwargs = {})
#   %exp_5 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%div_243,), kwargs = {})
#   %mul_916 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_915, %exp_5), kwargs = {})
#   %full_default_113 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_85 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_121, %mul_916, %full_default_113), kwargs = {})
#   %index_40 : [num_users=7] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1687, [%clamp_max_31, %clamp_max_30]), kwargs = {})
#   %eq_54 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_40, %index_40), kwargs = {})
#   %abs_93 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%index_40,), kwargs = {})
#   %ne_28 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_93, inf), kwargs = {})
#   %mul_1020 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_54, %ne_28), kwargs = {})
#   %ge_30 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%index_40, 0), kwargs = {})
#   %bitwise_and_125 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%mul_1020, %ge_30), kwargs = {})
#   %lt_22 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%index_40, 1), kwargs = {})
#   %bitwise_and_126 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_125, %lt_22), kwargs = {})
#   %eq_55 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%view_28, %view_28), kwargs = {})
#   %abs_94 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%view_28,), kwargs = {})
#   %ne_29 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_94, inf), kwargs = {})
#   %mul_1021 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_55, %ne_29), kwargs = {})
#   %logical_not_40 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_1021,), kwargs = {})
#   %any_21 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_40, 0), kwargs = {})
#   %logical_not_41 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_21,), kwargs = {})
#   %bitwise_and_127 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_126, %logical_not_41), kwargs = {})
#   %sub_110 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_29, %view_28), kwargs = {})
#   %pow_61 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_110, 2), kwargs = {})
#   %sum_37 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_61, [0]), kwargs = {})
#   %pow_62 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_37, 0.5), kwargs = {})
#   %sub_113 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_30, %view_28), kwargs = {})
#   %pow_63 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_113, 2), kwargs = {})
#   %sum_38 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_63, [0]), kwargs = {})
#   %pow_64 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_38, 0.5), kwargs = {})
#   %maximum_8 : [num_users=3] = call_function[target=torch.ops.aten.maximum.default](args = (%pow_62, %pow_64), kwargs = {})
#   %eq_56 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%maximum_8, %maximum_8), kwargs = {})
#   %abs_95 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%maximum_8,), kwargs = {})
#   %ne_30 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_95, inf), kwargs = {})
#   %mul_1022 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_56, %ne_30), kwargs = {})
#   %bitwise_and_128 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_127, %mul_1022), kwargs = {})
#   %gt_78 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%maximum_8, 1e-10), kwargs = {})
#   %bitwise_and_129 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_128, %gt_78), kwargs = {})
#   %bitwise_and_132 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_131, %bitwise_and_129), kwargs = {})
#   %index_44 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1887, [None, %clamp_max_31, %clamp_max_30]), kwargs = {})
#   %index_45 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1888, [None, %arg1_1, %arg2_1]), kwargs = {})
#   %eq_57 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_44, %index_45), kwargs = {})
#   %logical_not_42 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%eq_57,), kwargs = {})
#   %any_22 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_42, 0), kwargs = {})
#   %logical_not_43 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_22,), kwargs = {})
#   %bitwise_and_133 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_132, %logical_not_43), kwargs = {})
#   %gt_79 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%pow_44, 1e-08), kwargs = {})
#   %bitwise_and_134 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_133, %gt_79), kwargs = {})
#   %index_41 : [num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1882, [None, %clamp_max_31, %clamp_max_30]), kwargs = {})
#   %pow_65 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%index_41, 2), kwargs = {})
#   %sum_39 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_65, [0]), kwargs = {})
#   %pow_66 : [num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_39, 0.5), kwargs = {})
#   %gt_80 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%pow_66, 1e-08), kwargs = {})
#   %bitwise_and_135 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_134, %gt_80), kwargs = {})
#   %clamp_min_42 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%pow_66, 1e-12), kwargs = {})
#   %div_271 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%index_41, %clamp_min_42), kwargs = {})
#   %mul_1023 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_181, %div_271), kwargs = {})
#   %sum_40 : [num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_1023, [0]), kwargs = {})
#   %ge_31 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%sum_40, 0.95), kwargs = {})
#   %bitwise_and_136 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_135, %ge_31), kwargs = {})
#   %index_42 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1884, [%clamp_max_31, %clamp_max_30]), kwargs = {})
#   %index_43 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1886, [%arg1_1, %arg2_1]), kwargs = {})
#   %sub_114 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_42, %index_43), kwargs = {})
#   %abs_96 : [num_users=2] = call_function[target=torch.ops.aten.abs.default](args = (%sub_114,), kwargs = {})
#   %le_16 : [num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_96, 0.1), kwargs = {})
#   %bitwise_and_137 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_136, %le_16), kwargs = {})
#   %convert_element_type_73 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_28, torch.float32), kwargs = {})
#   %sub_115 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type_73, %convert_element_type_47), kwargs = {})
#   %pow_67 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_115, 2), kwargs = {})
#   %sum_41 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_67, [0]), kwargs = {})
#   %pow_68 : [num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_41, 0.5), kwargs = {})
#   %le_17 : [num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%pow_68, %clamp_min_27), kwargs = {})
#   %bitwise_and_138 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_137, %le_17), kwargs = {})
#   %sub_116 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sum_40, 0.95), kwargs = {})
#   %div_272 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_116, 0.05), kwargs = {})
#   %clamp_min_43 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_272, 0), kwargs = {})
#   %clamp_max_32 : [num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_43, 1), kwargs = {})
#   %div_273 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%abs_96, 0.1), kwargs = {})
#   %sub_117 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %div_273), kwargs = {})
#   %clamp_min_44 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_117, 0), kwargs = {})
#   %clamp_max_33 : [num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_44, 1), kwargs = {})
#   %mul_1024 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_max_32, %clamp_max_33), kwargs = {})
#   %neg_6 : [num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%pow_68,), kwargs = {})
#   %div_274 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg_6, %clamp_min_27), kwargs = {})
#   %exp_6 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%div_274,), kwargs = {})
#   %mul_1025 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_1024, %exp_6), kwargs = {})
#   %full_default_126 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_95 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_138, %mul_1025, %full_default_126), kwargs = {})
#   %index_46 : [num_users=7] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_1890, [%clamp_max_36, %clamp_max_35]), kwargs = {})
#   %eq_60 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_46, %index_46), kwargs = {})
#   %abs_103 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%index_46,), kwargs = {})
#   %ne_31 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_103, inf), kwargs = {})
#   %mul_1129 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_60, %ne_31), kwargs = {})
#   %ge_34 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%index_46, 0), kwargs = {})
#   %bitwise_and_142 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%mul_1129, %ge_34), kwargs = {})
#   %lt_25 : [num_users=1] = call_function[target=torch.ops.aten.lt.Scalar](args = (%index_46, 1), kwargs = {})
#   %bitwise_and_143 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_142, %lt_25), kwargs = {})
#   %eq_61 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%view_31, %view_31), kwargs = {})
#   %abs_104 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%view_31,), kwargs = {})
#   %ne_32 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_104, inf), kwargs = {})
#   %mul_1130 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_61, %ne_32), kwargs = {})
#   %logical_not_44 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_1130,), kwargs = {})
#   %any_23 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_44, 0), kwargs = {})
#   %logical_not_45 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_23,), kwargs = {})
#   %bitwise_and_144 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_143, %logical_not_45), kwargs = {})
#   %sub_122 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_32, %view_31), kwargs = {})
#   %pow_69 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_122, 2), kwargs = {})
#   %sum_42 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_69, [0]), kwargs = {})
#   %pow_70 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_42, 0.5), kwargs = {})
#   %sub_125 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_33, %view_31), kwargs = {})
#   %pow_71 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_125, 2), kwargs = {})
#   %sum_43 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_71, [0]), kwargs = {})
#   %pow_72 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_43, 0.5), kwargs = {})
#   %maximum_9 : [num_users=3] = call_function[target=torch.ops.aten.maximum.default](args = (%pow_70, %pow_72), kwargs = {})
#   %eq_62 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%maximum_9, %maximum_9), kwargs = {})
#   %abs_105 : [num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%maximum_9,), kwargs = {})
#   %ne_33 : [num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_105, inf), kwargs = {})
#   %mul_1131 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_62, %ne_33), kwargs = {})
#   %bitwise_and_145 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_144, %mul_1131), kwargs = {})
#   %gt_87 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%maximum_9, 1e-10), kwargs = {})
#   %bitwise_and_146 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_145, %gt_87), kwargs = {})
#   %bitwise_and_149 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_148, %bitwise_and_146), kwargs = {})
#   %index_50 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_2090, [None, %clamp_max_36, %clamp_max_35]), kwargs = {})
#   %index_51 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_2091, [None, %arg1_1, %arg2_1]), kwargs = {})
#   %eq_63 : [num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%index_50, %index_51), kwargs = {})
#   %logical_not_46 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%eq_63,), kwargs = {})
#   %any_24 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not_46, 0), kwargs = {})
#   %logical_not_47 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_24,), kwargs = {})
#   %bitwise_and_150 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_149, %logical_not_47), kwargs = {})
#   %gt_88 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%pow_44, 1e-08), kwargs = {})
#   %bitwise_and_151 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_150, %gt_88), kwargs = {})
#   %index_47 : [num_users=2] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_2085, [None, %clamp_max_36, %clamp_max_35]), kwargs = {})
#   %pow_73 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%index_47, 2), kwargs = {})
#   %sum_44 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_73, [0]), kwargs = {})
#   %pow_74 : [num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_44, 0.5), kwargs = {})
#   %gt_89 : [num_users=1] = call_function[target=torch.ops.aten.gt.Scalar](args = (%pow_74, 1e-08), kwargs = {})
#   %bitwise_and_152 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_151, %gt_89), kwargs = {})
#   %clamp_min_48 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%pow_74, 1e-12), kwargs = {})
#   %div_302 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%index_47, %clamp_min_48), kwargs = {})
#   %mul_1132 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_181, %div_302), kwargs = {})
#   %sum_45 : [num_users=2] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_1132, [0]), kwargs = {})
#   %ge_35 : [num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%sum_45, 0.95), kwargs = {})
#   %bitwise_and_153 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_152, %ge_35), kwargs = {})
#   %index_48 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_2087, [%clamp_max_36, %clamp_max_35]), kwargs = {})
#   %index_49 : [num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%select_2089, [%arg1_1, %arg2_1]), kwargs = {})
#   %sub_126 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%index_48, %index_49), kwargs = {})
#   %abs_106 : [num_users=2] = call_function[target=torch.ops.aten.abs.default](args = (%sub_126,), kwargs = {})
#   %le_18 : [num_users=1] = call_function[target=torch.ops.aten.le.Scalar](args = (%abs_106, 0.1), kwargs = {})
#   %bitwise_and_154 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_153, %le_18), kwargs = {})
#   %convert_element_type_81 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_31, torch.float32), kwargs = {})
#   %sub_127 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convert_element_type_81, %convert_element_type_47), kwargs = {})
#   %pow_75 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sub_127, 2), kwargs = {})
#   %sum_46 : [num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_75, [0]), kwargs = {})
#   %pow_76 : [num_users=2] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_46, 0.5), kwargs = {})
#   %le_19 : [num_users=1] = call_function[target=torch.ops.aten.le.Tensor](args = (%pow_76, %clamp_min_27), kwargs = {})
#   %bitwise_and_155 : [num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and_154, %le_19), kwargs = {})
#   %sub_128 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%sum_45, 0.95), kwargs = {})
#   %div_303 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%sub_128, 0.05), kwargs = {})
#   %clamp_min_49 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%div_303, 0), kwargs = {})
#   %clamp_max_37 : [num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_49, 1), kwargs = {})
#   %div_304 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%abs_106, 0.1), kwargs = {})
#   %sub_129 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (1, %div_304), kwargs = {})
#   %clamp_min_50 : [num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_129, 0), kwargs = {})
#   %clamp_max_38 : [num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_50, 1), kwargs = {})
#   %mul_1133 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%clamp_max_37, %clamp_max_38), kwargs = {})
#   %neg_7 : [num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%pow_76,), kwargs = {})
#   %div_305 : [num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%neg_7, %clamp_min_27), kwargs = {})
#   %exp_7 : [num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%div_305,), kwargs = {})
#   %mul_1134 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_1133, %exp_7), kwargs = {})
#   %full_default_139 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_105 : [num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%bitwise_and_155, %mul_1134, %full_default_139), kwargs = {})
triton_poi_fused__to_copy_abs_all_bitwise_and_clamp_clamp_min_div_eq_exp_ge_gt_index_le_linalg_vector_norm_lt_maximum_mul_ne_neg_rsub_scalar_tensor_sub_sum_where_12 = async_compile.triton('triton_poi_fused__to_copy_abs_all_bitwise_and_clamp_clamp_min_div_eq_exp_ge_gt_index_le_linalg_vector_norm_lt_maximum_mul_ne_neg_rsub_scalar_tensor_sub_sum_where_12', '''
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
''', device_str='cuda')


# kernel path: /data2/syq/stereo-oidn-seven-comparison-20261022/inductor/rn/crnqg6ans54gwbfbosczsfqmo6jbo6rvz3xmqodjepl22i6wttaq.py
# Topologically Sorted Source Nodes: [stack_34], Original ATen: [aten.stack]
# Source node to ATen node mapping:
#   stack_34 => cat_34
# Graph fragment:
#   %cat_34 : [num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%add_407, %add_815],), kwargs = {})
triton_poi_fused_stack_13 = async_compile.triton('triton_poi_fused_stack_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'in_ptr14': '*fp32', 'in_ptr15': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=84, cc=86, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, warp_size=32), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]], (16,): [['tt.divisibility', 16]], (17,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_stack_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'num_load': 16, 'num_reduction': 0, 'backend_hash': '29F2B9B886C58616D2BB0E915E350E62F3834460A30F937A653E082AAE8DE289', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'tiling_scores': {'x': 26611200}},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_stack_13(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, in_ptr14, in_ptr15, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 369600
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 420
    x0 = (xindex % 420)
    x2 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 440, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0 + 420*(x1)), tmp4 & xmask, other=0.0)
    tmp6 = 0.0
    tmp7 = triton_helpers.maximum(tmp5, tmp6)
    tmp8 = 1.0
    tmp9 = triton_helpers.minimum(tmp7, tmp8)
    tmp10 = tl.load(in_ptr1 + (x0 + 420*(x1)), tmp4 & xmask, other=0.0)
    tmp11 = tmp9 * tmp10
    tmp12 = tl.load(in_ptr2 + (x0 + 420*(x1)), tmp4 & xmask, other=0.0)
    tmp13 = triton_helpers.maximum(tmp12, tmp6)
    tmp14 = triton_helpers.minimum(tmp13, tmp8)
    tmp15 = tl.load(in_ptr3 + (x0 + 420*(x1)), tmp4 & xmask, other=0.0)
    tmp16 = tmp14 * tmp15
    tmp17 = tmp11 + tmp16
    tmp18 = tl.load(in_ptr4 + (x0 + 420*(x1)), tmp4 & xmask, other=0.0)
    tmp19 = triton_helpers.maximum(tmp18, tmp6)
    tmp20 = triton_helpers.minimum(tmp19, tmp8)
    tmp21 = tl.load(in_ptr5 + (x0 + 420*(x1)), tmp4 & xmask, other=0.0)
    tmp22 = tmp20 * tmp21
    tmp23 = tmp17 + tmp22
    tmp24 = tl.load(in_ptr6 + (x0 + 420*(x1)), tmp4 & xmask, other=0.0)
    tmp25 = triton_helpers.maximum(tmp24, tmp6)
    tmp26 = triton_helpers.minimum(tmp25, tmp8)
    tmp27 = tl.load(in_ptr7 + (x0 + 420*(x1)), tmp4 & xmask, other=0.0)
    tmp28 = tmp26 * tmp27
    tmp29 = tmp23 + tmp28
    tmp30 = tl.full(tmp29.shape, 0.0, tmp29.dtype)
    tmp31 = tl.where(tmp4, tmp29, tmp30)
    tmp32 = tmp0 >= tmp3
    tmp33 = tl.full([1], 880, tl.int64)
    tmp34 = tmp0 < tmp33
    tmp35 = tl.load(in_ptr8 + (x0 + 420*((-440) + x1)), tmp32 & xmask, other=0.0)
    tmp36 = 0.0
    tmp37 = triton_helpers.maximum(tmp35, tmp36)
    tmp38 = 1.0
    tmp39 = triton_helpers.minimum(tmp37, tmp38)
    tmp40 = tl.load(in_ptr9 + (x0 + 420*((-440) + x1)), tmp32 & xmask, other=0.0)
    tmp41 = tmp39 * tmp40
    tmp42 = tl.load(in_ptr10 + (x0 + 420*((-440) + x1)), tmp32 & xmask, other=0.0)
    tmp43 = triton_helpers.maximum(tmp42, tmp36)
    tmp44 = triton_helpers.minimum(tmp43, tmp38)
    tmp45 = tl.load(in_ptr11 + (x0 + 420*((-440) + x1)), tmp32 & xmask, other=0.0)
    tmp46 = tmp44 * tmp45
    tmp47 = tmp41 + tmp46
    tmp48 = tl.load(in_ptr12 + (x0 + 420*((-440) + x1)), tmp32 & xmask, other=0.0)
    tmp49 = triton_helpers.maximum(tmp48, tmp36)
    tmp50 = triton_helpers.minimum(tmp49, tmp38)
    tmp51 = tl.load(in_ptr13 + (x0 + 420*((-440) + x1)), tmp32 & xmask, other=0.0)
    tmp52 = tmp50 * tmp51
    tmp53 = tmp47 + tmp52
    tmp54 = tl.load(in_ptr14 + (x0 + 420*((-440) + x1)), tmp32 & xmask, other=0.0)
    tmp55 = triton_helpers.maximum(tmp54, tmp36)
    tmp56 = triton_helpers.minimum(tmp55, tmp38)
    tmp57 = tl.load(in_ptr15 + (x0 + 420*((-440) + x1)), tmp32 & xmask, other=0.0)
    tmp58 = tmp56 * tmp57
    tmp59 = tmp53 + tmp58
    tmp60 = tl.full(tmp59.shape, 0.0, tmp59.dtype)
    tmp61 = tl.where(tmp32, tmp59, tmp60)
    tmp62 = tl.where(tmp4, tmp31, tmp61)
    tl.store(out_ptr0 + (x2), tmp62, xmask)
''', device_str='cuda')


async_compile.wait(globals())
del async_compile

def call(args):
    arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1 = args
    args.clear()
    assert_size_stride(arg0_1, (2, 1, 1760, 1680), (59136000, 1, 1680, 1))
    assert_size_stride(arg1_1, (440, 420), (420, 1))
    assert_size_stride(arg2_1, (440, 420), (420, 1))
    assert_size_stride(arg3_1, (2, 4, 4), (16, 4, 1))
    assert_size_stride(arg4_1, (2, 4, 4), (16, 4, 1))
    assert_size_stride(arg5_1, (2, 4, 4), (16, 4, 1))
    assert_size_stride(arg6_1, (2, 3, 1760, 1680), (59136000, 1, 5040, 3))
    assert_size_stride(arg7_1, (2, 4, 1760, 1680), (59136000, 1, 6720, 4))
    assert_size_stride(arg8_1, (2, 2, 1760, 1680), (59136000, 1, 3360, 2))
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        buf8 = empty_strided_cuda((1320, 420), (420, 1), torch.float64)
        buf5 = reinterpret_tensor(buf8, (440, 420), (420, 1), 0)  # alias
        buf6 = reinterpret_tensor(buf8, (440, 420), (420, 1), 184800)  # alias
        buf7 = reinterpret_tensor(buf8, (440, 420), (420, 1), 369600)  # alias
        buf35 = empty_strided_cuda((1320, 420), (420, 1), torch.float64)
        buf32 = reinterpret_tensor(buf35, (440, 420), (420, 1), 0)  # alias
        buf33 = reinterpret_tensor(buf35, (440, 420), (420, 1), 184800)  # alias
        buf34 = reinterpret_tensor(buf35, (440, 420), (420, 1), 369600)  # alias
        buf44 = empty_strided_cuda((1320, 420), (420, 1), torch.float64)
        buf41 = reinterpret_tensor(buf44, (440, 420), (420, 1), 0)  # alias
        buf42 = reinterpret_tensor(buf44, (440, 420), (420, 1), 184800)  # alias
        buf43 = reinterpret_tensor(buf44, (440, 420), (420, 1), 369600)  # alias
        # Topologically Sorted Source Nodes: [double, x, truediv, mul, sub, mul_2, double_1, y, truediv_1, mul_1, sub_1, mul_3, add_2, getitem, double_2, mul_4, add_3, ones_like, mul_5, t, mul_14, mul_15, add_11, mul_16, add_12, mul_17, t_3, abs_1, gt, where, truediv_2, mul_18, mul_6, mul_7, add_5, mul_8, add_6, mul_9, t_1, truediv_3, mul_19, add_14, mul_10, mul_11, add_8, mul_12, add_9, mul_13, t_2, truediv_4, mul_20, add_15, truediv_5, mul_21, t_4, mul_30, mul_31, add_23, mul_32, add_24, mul_33, add_25, abs_2, gt_1, where_1, truediv_6, mul_22, mul_23, add_17, mul_24, add_18, mul_25, t_5, truediv_7, mul_26, mul_27, add_20, mul_28, add_21, mul_29, t_6, truediv_8, add_26, truediv_9, mul_34, sub_2, mul_36, truediv_10, mul_35, sub_3, mul_37, add_27, double_3, mul_38, add_28, ones_like_1, mul_39, t_7, mul_48, mul_49, add_36, mul_50, add_37, mul_51, t_10, abs_3, gt_2, where_2, truediv_11, mul_52, mul_40, mul_41, add_30, mul_42, add_31, mul_43, t_8, truediv_12, mul_53, add_39, mul_44, mul_45, add_33, mul_46, add_34, mul_47, t_9, truediv_13, mul_54, add_40, truediv_14, mul_55, t_11, mul_64, mul_65, add_48, mul_66, add_49, mul_67, add_50, abs_4, gt_3, where_3, truediv_15, mul_56, mul_57, add_42, mul_58, add_43, mul_59, t_12, truediv_16, mul_60, mul_61, add_45, mul_62, add_46, mul_63, t_13, truediv_17, truediv_18, mul_68, sub_5, mul_70, add_51, truediv_19, mul_69, sub_6, mul_71, add_52, double_4, mul_72, add_53, ones_like_2, mul_73, t_14, mul_82, mul_83, add_61, mul_84, add_62, mul_85, t_17, abs_5, gt_4, where_4, truediv_20, mul_86, mul_74, mul_75, add_55, mul_76, add_56, mul_77, t_15, truediv_21, mul_87, add_64, mul_78, mul_79, add_58, mul_80, add_59, mul_81, t_16, truediv_22, mul_88, add_65, truediv_23, mul_89, t_18, mul_98, mul_99, add_73, mul_100, add_74, mul_101, add_75, abs_6, gt_5, where_5, truediv_24, mul_90, mul_91, add_67, mul_92, add_68, mul_93, t_19, truediv_25, mul_94, mul_95, add_70, mul_96, add_71, mul_97, t_20, truediv_26], Original ATen: [aten._to_copy, aten.add, aten.div, aten.mul, aten.sub, aten.rsub, aten.index, aten.ones_like, aten.abs, aten.gt, aten.scalar_tensor, aten.where]
        stream0 = get_raw_stream(0)
        triton_poi_fused__to_copy_abs_add_div_gt_index_mul_ones_like_rsub_scalar_tensor_sub_where_0.run(arg3_1, arg2_1, arg1_1, arg0_1, arg4_1, buf5, buf6, buf7, buf32, buf33, buf34, buf41, buf42, buf43, 184800, stream=stream0)
        buf21 = empty_strided_cuda((1320, 420), (420, 1), torch.float64)
        buf18 = reinterpret_tensor(buf21, (440, 420), (420, 1), 0)  # alias
        buf19 = reinterpret_tensor(buf21, (440, 420), (420, 1), 184800)  # alias
        buf20 = reinterpret_tensor(buf21, (440, 420), (420, 1), 369600)  # alias
        buf22 = empty_strided_cuda((440, 420), (420, 1), torch.float64)
        buf26 = empty_strided_cuda((440, 420), (420, 1), torch.bool)
        buf45 = empty_strided_cuda((440, 420), (420, 1), torch.float64)
        buf48 = empty_strided_cuda((440, 420), (420, 1), torch.bool)
        # Topologically Sorted Source Nodes: [getitem, tw, mul_102, mul_103, add_76, mul_104, add_77, ones_like_3, mul_105, add_78, mul_106, mul_107, add_79, mul_108, add_80, mul_109, add_81, mul_110, mul_111, add_82, mul_112, add_83, mul_113, add_84, mul_114, mul_115, add_85, mul_116, add_86, mul_117, den, isfinite, ge, and_, lt, and__1, isfinite_1, all_1, and__2, sub_4, norm, sub_7, norm_1, fp, isfinite_4, all_4], Original ATen: [aten.index, aten._to_copy, aten.mul, aten.add, aten.ones_like, aten.eq, aten.abs, aten.ne, aten.ge, aten.bitwise_and, aten.lt, aten.all, aten.sub, aten.linalg_vector_norm, aten.maximum]
        stream0 = get_raw_stream(0)
        triton_poi_fused__to_copy_abs_add_all_bitwise_and_eq_ge_index_linalg_vector_norm_lt_maximum_mul_ne_ones_like_sub_1.run(arg5_1, buf8, arg1_1, arg2_1, arg0_1, buf35, buf44, buf18, buf19, buf20, buf22, buf26, buf45, buf48, 184800, stream=stream0)
        del buf32
        del buf33
        del buf34
        del buf41
        del buf42
        del buf43
        del buf5
        del buf6
        del buf7
        buf46 = empty_strided_cuda((4, 440, 420), (184832, 420, 1), torch.bool)
        # Topologically Sorted Source Nodes: [isfinite_3], Original ATen: [aten.eq, aten.abs, aten.ne, aten.mul]
        stream0 = get_raw_stream(0)
        triton_poi_fused_abs_eq_mul_ne_2.run(buf18, buf19, buf20, buf22, buf46, 739200, stream=stream0)
        del buf18
        del buf19
        del buf20
        buf49 = empty_strided_cuda((440, 420), (420, 1), torch.bool)
        buf53 = empty_strided_cuda((440, 420), (420, 1), torch.int64)
        buf54 = empty_strided_cuda((440, 420), (420, 1), torch.int64)
        buf52 = buf49; del buf49  # reuse
        buf92 = empty_strided_cuda((440, 420), (420, 1), torch.bool)
        buf97 = empty_strided_cuda((440, 420), (420, 1), torch.int64)
        buf134 = empty_strided_cuda((440, 420), (420, 1), torch.bool)
        buf139 = empty_strided_cuda((440, 420), (420, 1), torch.int64)
        buf96 = empty_strided_cuda((440, 420), (420, 1), torch.int64)
        buf138 = empty_strided_cuda((440, 420), (420, 1), torch.int64)
        buf95 = buf92; del buf92  # reuse
        buf137 = buf134; del buf134  # reuse
        buf176 = empty_strided_cuda((440, 420), (420, 1), torch.bool)
        buf181 = empty_strided_cuda((440, 420), (420, 1), torch.int64)
        buf180 = empty_strided_cuda((440, 420), (420, 1), torch.int64)
        buf179 = buf176; del buf176  # reuse
        buf63 = buf44; del buf44  # reuse
        buf60 = reinterpret_tensor(buf63, (440, 420), (420, 1), 0)  # alias
        buf61 = reinterpret_tensor(buf63, (440, 420), (420, 1), 184800)  # alias
        buf62 = reinterpret_tensor(buf63, (440, 420), (420, 1), 369600)  # alias
        buf73 = buf35; del buf35  # reuse
        buf70 = reinterpret_tensor(buf73, (440, 420), (420, 1), 0)  # alias
        buf71 = reinterpret_tensor(buf73, (440, 420), (420, 1), 184800)  # alias
        buf72 = reinterpret_tensor(buf73, (440, 420), (420, 1), 369600)  # alias
        buf82 = empty_strided_cuda((1320, 420), (420, 1), torch.float64)
        buf79 = reinterpret_tensor(buf82, (440, 420), (420, 1), 0)  # alias
        buf80 = reinterpret_tensor(buf82, (440, 420), (420, 1), 184800)  # alias
        buf81 = reinterpret_tensor(buf82, (440, 420), (420, 1), 369600)  # alias
        buf182 = empty_strided_cuda((440, 420), (420, 1), torch.float64)
        buf192 = empty_strided_cuda((440, 420), (420, 1), torch.float64)
        buf201 = empty_strided_cuda((440, 420), (420, 1), torch.float64)
        buf183 = empty_strided_cuda((440, 420), (420, 1), torch.float64)
        buf193 = empty_strided_cuda((440, 420), (420, 1), torch.float64)
        buf202 = empty_strided_cuda((440, 420), (420, 1), torch.float64)
        buf184 = empty_strided_cuda((440, 420), (420, 1), torch.float64)
        buf194 = empty_strided_cuda((440, 420), (420, 1), torch.float64)
        buf203 = empty_strided_cuda((440, 420), (420, 1), torch.float64)
        buf185 = empty_strided_cuda((440, 420), (420, 1), torch.float64)
        buf195 = empty_strided_cuda((440, 420), (420, 1), torch.float64)
        buf204 = empty_strided_cuda((440, 420), (420, 1), torch.float64)
        # Topologically Sorted Source Nodes: [mul_118, add_88, px, nan_to_num, sub_9, floor, bx, mul_120, add_89, sub_8, py, nan_to_num_1, sub_10, floor_1, by, isfinite_2, and__3, gt_6, valid, all_2, gt_8, and__5, abs_8, le, all_3, and__6, ge_1, and__7, le_1, and__8, projvalid, and__18, ix, ge_2, lt_1, and__10, iy, ge_3, and__11, lt_2, inside, and__19, sy, sx, getitem_125, double_6, x_1, truediv_29, mul_127, sub_17, mul_129, double_7, y_1, truediv_30, mul_128, sub_18, mul_130, add_96, double_8, mul_131, add_97, ones_like_4, mul_132, t_21, mul_141, mul_142, add_105, mul_143, add_106, mul_144, t_24, abs_9, gt_9, where_7, truediv_31, mul_145, mul_133, mul_134, add_99, mul_135, add_100, mul_136, t_22, truediv_32, mul_146, add_108, mul_137, mul_138, add_102, mul_139, add_103, mul_140, t_23, truediv_33, mul_147, add_109, truediv_34, mul_148, t_25, mul_157, mul_158, add_117, mul_159, add_118, mul_160, add_119, abs_10, gt_10, where_8, truediv_35, mul_149, mul_150, add_111, mul_151, add_112, mul_152, t_26, truediv_36, mul_153, mul_154, add_114, mul_155, add_115, mul_156, t_27, truediv_37, add_120, truediv_38, mul_161, sub_19, mul_163, truediv_39, mul_162, sub_20, mul_164, add_121, double_9, mul_165, add_122, ones_like_5, mul_166, t_28, mul_175, mul_176, add_130, mul_177, add_131, mul_178, t_31, abs_11, gt_11, where_9, truediv_40, mul_179, mul_167, mul_168, add_124, mul_169, add_125, mul_170, t_29, truediv_41, mul_180, add_133, mul_171, mul_172, add_127, mul_173, add_128, mul_174, t_30, truediv_42, mul_181, add_134, truediv_43, mul_182, t_32, mul_191, mul_192, add_142, mul_193, add_143, mul_194, add_144, abs_12, gt_12, where_10, truediv_44, mul_183, mul_184, add_136, mul_185, add_137, mul_186, t_33, truediv_45, mul_187, mul_188, add_139, mul_189, add_140, mul_190, t_34, truediv_46, truediv_47, mul_195, sub_22, mul_197, add_145, truediv_48, mul_196, sub_23, mul_198, add_146, double_10, mul_199, add_147, ones_like_6, mul_200, t_35, mul_209, mul_210, add_155, mul_211, add_156, mul_212, t_38, abs_13, gt_13, where_11, truediv_49, mul_213, mul_201, mul_202, add_149, mul_203, add_150, mul_204, t_36, truediv_50, mul_214, add_158, mul_205, mul_206, add_152, mul_207, add_153, mul_208, t_37, truediv_51, mul_215, add_159, truediv_52, mul_216, t_39, mul_225, mul_226, add_167, mul_227, add_168, mul_228, add_169, abs_14, gt_14, where_12, truediv_53, mul_217, mul_218, add_161, mul_219, add_162, mul_220, t_40, truediv_54, mul_221, mul_222, add_164, mul_223, add_165, mul_224, t_41, truediv_55, and__35, ix_1, ge_6, lt_4, and__27, iy_1, ge_7, and__28, lt_5, inside_1, and__36, sy_1, sx_1, and__52, ix_2, ge_10, lt_7, and__44, iy_2, ge_11, and__45, lt_8, inside_2, and__53, sy_2, sx_2, and__69, ix_3, ge_14, lt_10, and__61, iy_3, ge_15, and__62, lt_11, inside_3, and__70, sy_3, sx_3, getitem_437, double_21, x_4, truediv_122, mul_445, sub_53, mul_447, double_22, y_4, truediv_123, mul_446, sub_54, mul_448, add_333, double_23, mul_449, add_334, ones_like_13, mul_450, t_84, mul_459, mul_460, add_342, mul_461, add_343, mul_462, t_87, mul_451, mul_452, add_336, mul_453, add_337, mul_454, t_85, mul_455, mul_456, add_339, mul_457, add_340, mul_458, t_86, add_357, truediv_131, mul_479, sub_55, mul_481, truediv_132, mul_480, sub_56, mul_482, add_358, double_24, mul_483, add_359, ones_like_14, mul_484, t_91, mul_493, mul_494, add_367, mul_495, add_368, mul_496, t_94, mul_485, mul_486, add_361, mul_487, add_362, mul_488, t_92, mul_489, mul_490, add_364, mul_491, add_365, mul_492, t_93, truediv_140, mul_513, sub_58, mul_515, add_382, truediv_141, mul_514, sub_59, mul_516, add_383, double_25, mul_517, add_384, ones_like_15, mul_518, t_98, mul_527, mul_528, add_392, mul_529, add_393, mul_530, t_101, mul_519, mul_520, add_386, mul_521, add_387, mul_522, t_99, mul_523, mul_524, add_389, mul_525, add_390, mul_526, t_100], Original ATen: [aten.mul, aten.add, aten.nan_to_num, aten.sub, aten.floor, aten._to_copy, aten.rsub, aten.eq, aten.abs, aten.ne, aten.bitwise_and, aten.gt, aten.all, aten.le, aten.ge, aten.lt, aten.clamp, aten.index, aten.div, aten.ones_like, aten.scalar_tensor, aten.where]
        stream0 = get_raw_stream(0)
        triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_div_eq_floor_ge_gt_index_le_lt_mul_nan_to_num_ne_ones_like_rsub_scalar_tensor_sub_where_3.run(buf52, buf95, buf137, buf179, buf46, buf22, buf21, buf26, buf45, buf48, arg3_1, arg0_1, arg4_1, buf53, buf54, buf97, buf139, buf96, buf138, buf181, buf180, buf60, buf61, buf62, buf70, buf71, buf72, buf79, buf80, buf81, buf182, buf192, buf201, buf183, buf193, buf202, buf184, buf194, buf203, buf185, buf195, buf204, 184800, stream=stream0)
        buf89 = empty_strided_cuda((440, 420), (420, 1), torch.float32)
        buf84 = buf52; del buf52  # reuse
        buf88 = empty_strided_cuda((440, 420), (420, 1), torch.float32)
        buf130 = empty_strided_cuda((440, 420), (420, 1), torch.float32)
        buf17 = empty_strided_cuda((1320, 420), (420, 1), torch.float64)
        buf14 = reinterpret_tensor(buf17, (440, 420), (420, 1), 0)  # alias
        buf15 = reinterpret_tensor(buf17, (440, 420), (420, 1), 184800)  # alias
        buf16 = reinterpret_tensor(buf17, (440, 420), (420, 1), 369600)  # alias
        # Topologically Sorted Source Nodes: [tw, double_26, x_5, truediv_153, mul_551, sub_65, mul_553, double_27, y_5, truediv_154, mul_552, sub_66, mul_554, add_410, getitem_541, double_28, mul_555, add_411, ones_like_16, mul_556, t_105, mul_565, mul_566, add_419, mul_567, add_420, mul_568, t_108, abs_37, gt_45, where_35, truediv_155, mul_569, mul_557, mul_558, add_413, mul_559, add_414, mul_560, t_106, truediv_156, mul_570, add_422, mul_561, mul_562, add_416, mul_563, add_417, mul_564, t_107, truediv_157, mul_571, add_423, truediv_158, mul_572, t_109, mul_581, mul_582, add_431, mul_583, add_432, mul_584, add_433, abs_38, gt_46, where_36, truediv_159, mul_573, mul_574, add_425, mul_575, add_426, mul_576, t_110, truediv_160, mul_577, mul_578, add_428, mul_579, add_429, mul_580, t_111, truediv_161, getitem_125, isfinite_5, ge_4, and__13, lt_3, and__14, isfinite_6, all_5, and__15, sub_21, norm_3, sub_24, norm_4, fp_1, isfinite_7, and__16, gt_15, valid_1, and__20, getitem_227, getitem_228, eq, all_6, good, getitem_225, getitem_226, sub_25, rough, sw, sub_26, delta, getitem_329, getitem_330, sub_37, rough_1], Original ATen: [aten._to_copy, aten.add, aten.div, aten.mul, aten.sub, aten.rsub, aten.index, aten.ones_like, aten.abs, aten.gt, aten.scalar_tensor, aten.where, aten.eq, aten.ne, aten.ge, aten.bitwise_and, aten.lt, aten.all, aten.linalg_vector_norm, aten.maximum]
        stream0 = get_raw_stream(0)
        triton_poi_fused__to_copy_abs_add_all_bitwise_and_div_eq_ge_gt_index_linalg_vector_norm_lt_maximum_mul_ne_ones_like_rsub_scalar_tensor_sub_where_4.run(buf84, buf73, buf63, buf82, buf8, arg3_1, arg2_1, arg1_1, arg0_1, buf53, buf54, arg8_1, arg7_1, buf96, buf97, arg4_1, buf89, buf88, buf130, buf14, buf15, buf16, 184800, stream=stream0)
        del buf60
        del buf61
        del buf62
        del buf70
        del buf71
        del buf72
        del buf79
        del buf80
        del buf81
        buf25 = empty_strided_cuda((440, 420), (420, 1), torch.float32)
        buf91 = empty_strided_cuda((440, 420), (420, 1), torch.float32)
        buf133 = empty_strided_cuda((440, 420), (420, 1), torch.float32)
        buf175 = empty_strided_cuda((440, 420), (420, 1), torch.float32)
        # Topologically Sorted Source Nodes: [mul_118, add_88, px, nan_to_num, sub_9, floor, bx, add_90, fx, sub_13, mul_120, add_89, sub_8, py, nan_to_num_1, sub_10, floor_1, by, add_91, fy, sub_14, weight, float_5, nan_to_num_2, sub_15, weight_1, float_8, nan_to_num_3, sub_16, weight_2, float_11, nan_to_num_4, weight_3, float_14, nan_to_num_5], Original ATen: [aten.mul, aten.add, aten.nan_to_num, aten.sub, aten.floor, aten._to_copy, aten.rsub]
        stream0 = get_raw_stream(0)
        triton_poi_fused__to_copy_add_floor_mul_nan_to_num_rsub_sub_5.run(buf21, buf22, buf25, buf91, buf133, buf175, 184800, stream=stream0)
        del buf14
        del buf15
        del buf16
        del buf22
        buf106 = buf21; del buf21  # reuse
        buf103 = reinterpret_tensor(buf106, (440, 420), (420, 1), 0)  # alias
        buf104 = reinterpret_tensor(buf106, (440, 420), (420, 1), 184800)  # alias
        buf105 = reinterpret_tensor(buf106, (440, 420), (420, 1), 369600)  # alias
        buf116 = buf82; del buf82  # reuse
        buf113 = reinterpret_tensor(buf116, (440, 420), (420, 1), 0)  # alias
        buf114 = reinterpret_tensor(buf116, (440, 420), (420, 1), 184800)  # alias
        buf115 = reinterpret_tensor(buf116, (440, 420), (420, 1), 369600)  # alias
        buf125 = buf73; del buf73  # reuse
        buf122 = reinterpret_tensor(buf125, (440, 420), (420, 1), 0)  # alias
        buf123 = reinterpret_tensor(buf125, (440, 420), (420, 1), 184800)  # alias
        buf124 = reinterpret_tensor(buf125, (440, 420), (420, 1), 369600)  # alias
        buf148 = buf63; del buf63  # reuse
        buf145 = reinterpret_tensor(buf148, (440, 420), (420, 1), 0)  # alias
        buf146 = reinterpret_tensor(buf148, (440, 420), (420, 1), 184800)  # alias
        buf147 = reinterpret_tensor(buf148, (440, 420), (420, 1), 369600)  # alias
        buf158 = empty_strided_cuda((1320, 420), (420, 1), torch.float64)
        buf155 = reinterpret_tensor(buf158, (440, 420), (420, 1), 0)  # alias
        buf156 = reinterpret_tensor(buf158, (440, 420), (420, 1), 184800)  # alias
        buf157 = reinterpret_tensor(buf158, (440, 420), (420, 1), 369600)  # alias
        buf167 = empty_strided_cuda((1320, 420), (420, 1), torch.float64)
        buf164 = reinterpret_tensor(buf167, (440, 420), (420, 1), 0)  # alias
        buf165 = reinterpret_tensor(buf167, (440, 420), (420, 1), 184800)  # alias
        buf166 = reinterpret_tensor(buf167, (440, 420), (420, 1), 369600)  # alias
        # Topologically Sorted Source Nodes: [sy_1, getitem_229, double_11, x_2, truediv_60, mul_233, sub_29, mul_235, double_12, y_2, truediv_61, mul_234, sub_30, mul_236, add_175, double_13, mul_237, add_176, ones_like_7, mul_238, t_42, mul_247, mul_248, add_184, mul_249, add_185, mul_250, t_45, abs_16, gt_18, where_14, truediv_62, mul_251, mul_239, mul_240, add_178, mul_241, add_179, mul_242, t_43, truediv_63, mul_252, add_187, mul_243, mul_244, add_181, mul_245, add_182, mul_246, t_44, truediv_64, mul_253, add_188, truediv_65, mul_254, t_46, mul_263, mul_264, add_196, mul_265, add_197, mul_266, add_198, abs_17, gt_19, where_15, truediv_66, mul_255, mul_256, add_190, mul_257, add_191, mul_258, t_47, truediv_67, mul_259, mul_260, add_193, mul_261, add_194, mul_262, t_48, truediv_68, add_199, truediv_69, mul_267, sub_31, mul_269, truediv_70, mul_268, sub_32, mul_270, add_200, double_14, mul_271, add_201, ones_like_8, mul_272, t_49, mul_281, mul_282, add_209, mul_283, add_210, mul_284, t_52, abs_18, gt_20, where_16, truediv_71, mul_285, mul_273, mul_274, add_203, mul_275, add_204, mul_276, t_50, truediv_72, mul_286, add_212, mul_277, mul_278, add_206, mul_279, add_207, mul_280, t_51, truediv_73, mul_287, add_213, truediv_74, mul_288, t_53, mul_297, mul_298, add_221, mul_299, add_222, mul_300, add_223, abs_19, gt_21, where_17, truediv_75, mul_289, mul_290, add_215, mul_291, add_216, mul_292, t_54, truediv_76, mul_293, mul_294, add_218, mul_295, add_219, mul_296, t_55, truediv_77, truediv_78, mul_301, sub_34, mul_303, add_224, truediv_79, mul_302, sub_35, mul_304, add_225, double_15, mul_305, add_226, ones_like_9, mul_306, t_56, mul_315, mul_316, add_234, mul_317, add_235, mul_318, t_59, abs_20, gt_22, where_18, truediv_80, mul_319, mul_307, mul_308, add_228, mul_309, add_229, mul_310, t_57, truediv_81, mul_320, add_237, mul_311, mul_312, add_231, mul_313, add_232, mul_314, t_58, truediv_82, mul_321, add_238, truediv_83, mul_322, t_60, mul_331, mul_332, add_246, mul_333, add_247, mul_334, add_248, abs_21, gt_23, where_19, truediv_84, mul_323, mul_324, add_240, mul_325, add_241, mul_326, t_61, truediv_85, mul_327, mul_328, add_243, mul_329, add_244, mul_330, t_62, truediv_86, sy_2, getitem_333, double_16, x_3, truediv_91, mul_339, sub_41, mul_341, double_17, y_3, truediv_92, mul_340, sub_42, mul_342, add_254, double_18, mul_343, add_255, ones_like_10, mul_344, t_63, mul_353, mul_354, add_263, mul_355, add_264, mul_356, t_66, abs_23, gt_27, where_21, truediv_93, mul_357, mul_345, mul_346, add_257, mul_347, add_258, mul_348, t_64, truediv_94, mul_358, add_266, mul_349, mul_350, add_260, mul_351, add_261, mul_352, t_65, truediv_95, mul_359, add_267, truediv_96, mul_360, t_67, mul_369, mul_370, add_275, mul_371, add_276, mul_372, add_277, abs_24, gt_28, where_22, truediv_97, mul_361, mul_362, add_269, mul_363, add_270, mul_364, t_68, truediv_98, mul_365, mul_366, add_272, mul_367, add_273, mul_368, t_69, truediv_99, add_278, truediv_100, mul_373, sub_43, mul_375, truediv_101, mul_374, sub_44, mul_376, add_279, double_19, mul_377, add_280, ones_like_11, mul_378, t_70, mul_387, mul_388, add_288, mul_389, add_289, mul_390, t_73, abs_25, gt_29, where_23, truediv_102, mul_391, mul_379, mul_380, add_282, mul_381, add_283, mul_382, t_71, truediv_103, mul_392, add_291, mul_383, mul_384, add_285, mul_385, add_286, mul_386, t_72, truediv_104, mul_393, add_292, truediv_105, mul_394, t_74, mul_403, mul_404, add_300, mul_405, add_301, mul_406, add_302, abs_26, gt_30, where_24, truediv_106, mul_395, mul_396, add_294, mul_397, add_295, mul_398, t_75, truediv_107, mul_399, mul_400, add_297, mul_401, add_298, mul_402, t_76, truediv_108, truediv_109, mul_407, sub_46, mul_409, add_303, truediv_110, mul_408, sub_47, mul_410, add_304, double_20, mul_411, add_305, ones_like_12, mul_412, t_77, mul_421, mul_422, add_313, mul_423, add_314, mul_424, t_80, abs_27, gt_31, where_25, truediv_111, mul_425, mul_413, mul_414, add_307, mul_415, add_308, mul_416, t_78, truediv_112, mul_426, add_316, mul_417, mul_418, add_310, mul_419, add_311, mul_420, t_79, truediv_113, mul_427, add_317, truediv_114, mul_428, t_81, mul_437, mul_438, add_325, mul_439, add_326, mul_440, add_327, abs_28, gt_32, where_26, truediv_115, mul_429, mul_430, add_319, mul_431, add_320, mul_432, t_82, truediv_116, mul_433, mul_434, add_322, mul_435, add_323, mul_436, t_83, truediv_117], Original ATen: [aten.clamp, aten.index, aten._to_copy, aten.add, aten.div, aten.mul, aten.sub, aten.rsub, aten.ones_like, aten.abs, aten.gt, aten.scalar_tensor, aten.where]
        stream0 = get_raw_stream(0)
        triton_poi_fused__to_copy_abs_add_clamp_div_gt_index_mul_ones_like_rsub_scalar_tensor_sub_where_6.run(arg3_1, buf97, buf96, arg0_1, buf139, buf138, arg4_1, buf103, buf104, buf105, buf113, buf114, buf115, buf122, buf123, buf124, buf145, buf146, buf147, buf155, buf156, buf157, buf164, buf165, buf166, 184800, stream=stream0)
        buf190 = empty_strided_cuda((1320, 420), (420, 1), torch.float64)
        buf187 = reinterpret_tensor(buf190, (440, 420), (420, 1), 0)  # alias
        buf188 = reinterpret_tensor(buf190, (440, 420), (420, 1), 184800)  # alias
        buf189 = reinterpret_tensor(buf190, (440, 420), (420, 1), 369600)  # alias
        buf200 = empty_strided_cuda((1320, 420), (420, 1), torch.float64)
        buf197 = reinterpret_tensor(buf200, (440, 420), (420, 1), 0)  # alias
        buf198 = reinterpret_tensor(buf200, (440, 420), (420, 1), 184800)  # alias
        buf199 = reinterpret_tensor(buf200, (440, 420), (420, 1), 369600)  # alias
        buf209 = empty_strided_cuda((1320, 420), (420, 1), torch.float64)
        buf206 = reinterpret_tensor(buf209, (440, 420), (420, 1), 0)  # alias
        buf207 = reinterpret_tensor(buf209, (440, 420), (420, 1), 184800)  # alias
        buf208 = reinterpret_tensor(buf209, (440, 420), (420, 1), 369600)  # alias
        # Topologically Sorted Source Nodes: [abs_30, gt_36, where_28, truediv_124, mul_463, truediv_125, mul_464, add_345, truediv_126, mul_465, add_346, truediv_127, mul_466, t_88, mul_475, mul_476, add_354, mul_477, add_355, mul_478, add_356, abs_31, gt_37, where_29, truediv_128, mul_467, mul_468, add_348, mul_469, add_349, mul_470, t_89, truediv_129, mul_471, mul_472, add_351, mul_473, add_352, mul_474, t_90, truediv_130, abs_32, gt_38, where_30, truediv_133, mul_497, truediv_134, mul_498, add_370, truediv_135, mul_499, add_371, truediv_136, mul_500, t_95, mul_509, mul_510, add_379, mul_511, add_380, mul_512, add_381, abs_33, gt_39, where_31, truediv_137, mul_501, mul_502, add_373, mul_503, add_374, mul_504, t_96, truediv_138, mul_505, mul_506, add_376, mul_507, add_377, mul_508, t_97, truediv_139, abs_34, gt_40, where_32, truediv_142, mul_531, truediv_143, mul_532, add_395, truediv_144, mul_533, add_396, truediv_145, mul_534, t_102, mul_543, mul_544, add_404, mul_545, add_405, mul_546, add_406, abs_35, gt_41, where_33, truediv_146, mul_535, mul_536, add_398, mul_537, add_399, mul_538, t_103, truediv_147, mul_539, mul_540, add_401, mul_541, add_402, mul_542, t_104, truediv_148], Original ATen: [aten.abs, aten.gt, aten.scalar_tensor, aten.where, aten.div, aten.mul, aten.add]
        stream0 = get_raw_stream(0)
        triton_poi_fused_abs_add_div_gt_mul_scalar_tensor_where_7.run(arg4_1, buf182, buf183, buf184, buf185, buf192, buf193, buf194, buf195, buf201, buf202, buf203, buf204, buf187, buf188, buf189, buf197, buf198, buf199, buf206, buf207, buf208, 184800, stream=stream0)
        del buf103
        del buf104
        del buf105
        del buf113
        del buf114
        del buf115
        del buf122
        del buf123
        del buf124
        del buf145
        del buf146
        del buf147
        del buf155
        del buf156
        del buf157
        del buf164
        del buf165
        del buf166
        del buf182
        del buf183
        del buf184
        del buf185
        del buf192
        del buf193
        del buf194
        del buf195
        del buf201
        del buf202
        buf220 = empty_strided_cuda((1320, 420), (420, 1), torch.float64)
        buf217 = reinterpret_tensor(buf220, (440, 420), (420, 1), 0)  # alias
        buf218 = reinterpret_tensor(buf220, (440, 420), (420, 1), 184800)  # alias
        buf219 = reinterpret_tensor(buf220, (440, 420), (420, 1), 369600)  # alias
        buf221 = buf204; del buf204  # reuse
        buf225 = buf48; del buf48  # reuse
        buf211 = buf179; del buf179  # reuse
        buf234 = empty_strided_cuda((1320, 420), (420, 1), torch.float64)
        buf231 = reinterpret_tensor(buf234, (440, 420), (420, 1), 0)  # alias
        buf232 = reinterpret_tensor(buf234, (440, 420), (420, 1), 184800)  # alias
        buf233 = reinterpret_tensor(buf234, (440, 420), (420, 1), 369600)  # alias
        buf243 = empty_strided_cuda((1320, 420), (420, 1), torch.float64)
        buf240 = reinterpret_tensor(buf243, (440, 420), (420, 1), 0)  # alias
        buf241 = reinterpret_tensor(buf243, (440, 420), (420, 1), 184800)  # alias
        buf242 = reinterpret_tensor(buf243, (440, 420), (420, 1), 369600)  # alias
        buf127 = buf95; del buf95  # reuse
        buf169 = buf137; del buf137  # reuse
        buf170 = empty_strided_cuda((440, 420), (420, 1), torch.float32)
        buf212 = empty_strided_cuda((440, 420), (420, 1), torch.float32)
        buf86 = empty_strided_cuda((440, 420), (420, 1), torch.float32)
        buf128 = empty_strided_cuda((440, 420), (420, 1), torch.float32)
        buf90 = buf86; del buf86  # reuse
        buf132 = buf128; del buf128  # reuse
        buf174 = buf170; del buf170  # reuse
        buf216 = buf212; del buf212  # reuse
        # Topologically Sorted Source Nodes: [tw, double_26, x_5, double_27, y_5, getitem_541, tn, tnlen, gt_16, and__22, sn, snlen, gt_17, and__23, clamp_min, tn_1, clamp_min_2, sn_1, mul_229, dot, ge_5, and__24, le_2, and__25, tf, mul_122, tolerance, le_3, good_1, sub_27, truediv_57, clamp_2, truediv_58, sub_28, clamp_3, mul_230, neg, truediv_59, exp, quality, where_13, getitem_229, isfinite_8, ge_8, and__30, lt_6, and__31, isfinite_9, all_7, and__32, sub_33, norm_7, sub_36, norm_8, fp_2, isfinite_10, and__33, gt_24, valid_2, and__37, getitem_331, getitem_332, eq_1, all_8, good_2, gt_25, and__39, sn_2, snlen_1, gt_26, and__40, clamp_min_3, sn_3, mul_335, dot_1, ge_9, and__41, le_4, and__42, sw_1, sub_38, delta_1, le_5, good_3, sub_39, truediv_88, clamp_7, truediv_89, sub_40, clamp_8, mul_336, neg_1, truediv_90, exp_1, quality_1, where_20, getitem_333, isfinite_11, ge_12, and__47, lt_9, and__48, isfinite_12, all_9, and__49, sub_45, norm_11, sub_48, norm_12, fp_3, isfinite_13, and__50, gt_33, valid_3, and__54, getitem_435, getitem_436, eq_2, all_10, good_4, gt_34, and__56, sn_4, snlen_2, gt_35, and__57, clamp_min_4, sn_5, mul_441, dot_2, ge_13, and__58, getitem_433, getitem_434, sub_49, rough_2, le_6, and__59, sw_2, sub_50, delta_2, le_7, good_5, sub_51, truediv_119, clamp_12, truediv_120, sub_52, clamp_13, mul_442, neg_2, truediv_121, exp_2, quality_2, where_27, getitem_437, isfinite_14, ge_16, and__64, lt_12, and__65, isfinite_15, all_11, and__66, sub_57, norm_15, sub_60, norm_16, fp_4, isfinite_16, and__67, gt_42, valid_4, and__71, getitem_539, getitem_540, eq_3, all_12, good_6, gt_43, and__73, sn_6, snlen_3, gt_44, and__74, clamp_min_5, sn_7, mul_547, dot_3, ge_17, and__75, getitem_537, getitem_538, sub_61, rough_3, le_8, and__76, sw_3, sub_62, delta_3, le_9, good_7, sub_63, truediv_150, clamp_17, truediv_151, sub_64, clamp_18, mul_548, neg_3, truediv_152, exp_3, quality_3, where_34, mul_653, mul_654, add_484, mul_655, add_485, ones_like_19, mul_656, add_486, mul_657, mul_658, add_487, mul_659, add_488, mul_660, add_489, mul_661, mul_662, add_490, mul_663, add_491, mul_664, add_492, mul_665, mul_666, add_493, mul_667, add_494, mul_668, den_1, isfinite_17, ge_18, and__78, lt_13, and__79, isfinite_18, all_13, and__80, add_434, truediv_162, mul_585, sub_67, mul_587, truediv_163, mul_586, sub_68, mul_588, add_435, double_29, mul_589, add_436, ones_like_17, mul_590, t_112, mul_599, mul_600, add_444, mul_601, add_445, mul_602, t_115, abs_39, gt_47, where_37, truediv_164, mul_603, mul_591, mul_592, add_438, mul_593, add_439, mul_594, t_113, truediv_165, mul_604, add_447, mul_595, mul_596, add_441, mul_597, add_442, mul_598, t_114, truediv_166, mul_605, add_448, truediv_167, mul_606, t_116, mul_615, mul_616, add_456, mul_617, add_457, mul_618, add_458, abs_40, gt_48, where_38, truediv_168, mul_607, mul_608, add_450, mul_609, add_451, mul_610, t_117, truediv_169, mul_611, mul_612, add_453, mul_613, add_454, mul_614, t_118, truediv_170, truediv_171, mul_619, sub_70, mul_621, add_459, truediv_172, mul_620, sub_71, mul_622, add_460, double_30, mul_623, add_461, ones_like_18, mul_624, t_119, mul_633, mul_634, add_469, mul_635, add_470, mul_636, t_122, abs_41, gt_49, where_39, truediv_173, mul_637, mul_625, mul_626, add_463, mul_627, add_464, mul_628, t_120, truediv_174, mul_638, add_472, mul_629, mul_630, add_466, mul_631, add_467, mul_632, t_121, truediv_175, mul_639, add_473, truediv_176, mul_640, t_123, mul_649, mul_650, add_481, mul_651, add_482, mul_652, add_483, abs_42, gt_50, where_40, truediv_177, mul_641, mul_642, add_475, mul_643, add_476, mul_644, t_124, truediv_178, mul_645, mul_646, add_478, mul_647, add_479, mul_648, t_125, truediv_179], Original ATen: [aten._to_copy, aten.add, aten.index, aten.linalg_vector_norm, aten.gt, aten.bitwise_and, aten.clamp_min, aten.div, aten.mul, aten.sum, aten.ge, aten.le, aten.sub, aten.clamp, aten.rsub, aten.neg, aten.exp, aten.scalar_tensor, aten.where, aten.eq, aten.abs, aten.ne, aten.lt, aten.all, aten.maximum, aten.ones_like]
        stream0 = get_raw_stream(0)
        triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_clamp_min_div_eq_exp_ge_gt_index_le_linalg_vector_norm_lt_maximum_mul_ne_neg_ones_like_rsub_scalar_tensor_sub_sum_where_8.run(buf211, buf127, buf169, buf90, buf132, buf174, buf216, arg5_1, buf17, buf180, buf181, arg0_1, buf190, arg1_1, arg2_1, arg3_1, buf200, buf209, buf8, arg8_1, buf138, buf139, arg7_1, arg4_1, buf158, buf148, buf167, buf96, buf97, buf106, buf116, buf125, arg6_1, buf53, buf54, buf84, buf88, buf89, buf45, buf130, buf217, buf218, buf219, buf221, buf225, buf231, buf232, buf233, buf240, buf241, buf242, 184800, stream=stream0)
        del arg5_1
        del buf106
        del buf116
        del buf125
        del buf187
        del buf188
        del buf189
        del buf197
        del buf198
        del buf199
        del buf206
        del buf207
        del buf208
        buf224 = buf89; del buf89  # reuse
        buf290 = buf88; del buf88  # reuse
        buf332 = buf130; del buf130  # reuse
        buf374 = empty_strided_cuda((440, 420), (420, 1), torch.float32)
        # Topologically Sorted Source Nodes: [mul_669, add_496, px_1, nan_to_num_6, sub_74, floor_2, bx_1, add_498, fx_1, sub_78, mul_671, add_497, sub_73, py_1, nan_to_num_7, sub_75, floor_3, by_1, add_499, fy_1, sub_79, weight_4, float_19, nan_to_num_8, sub_80, weight_5, float_22, nan_to_num_9, sub_81, weight_6, float_25, nan_to_num_10, weight_7, float_28, nan_to_num_11], Original ATen: [aten.mul, aten.add, aten.nan_to_num, aten.sub, aten.floor, aten._to_copy, aten.rsub]
        stream0 = get_raw_stream(0)
        triton_poi_fused__to_copy_add_floor_mul_nan_to_num_rsub_sub_5.run(buf220, buf221, buf224, buf290, buf332, buf374, 184800, stream=stream0)
        buf245 = buf46; del buf46  # reuse
        # Topologically Sorted Source Nodes: [isfinite_20], Original ATen: [aten.eq, aten.abs, aten.ne, aten.mul]
        stream0 = get_raw_stream(0)
        triton_poi_fused_abs_eq_mul_ne_2.run(buf217, buf218, buf219, buf221, buf245, 739200, stream=stream0)
        del buf217
        del buf218
        del buf219
        del buf231
        del buf232
        del buf233
        del buf240
        del buf241
        del buf242
        buf246 = buf84; del buf84  # reuse
        buf248 = buf211; del buf211  # reuse
        buf249 = buf169; del buf169  # reuse
        buf250 = buf127; del buf127  # reuse
        buf252 = buf97; del buf97  # reuse
        buf253 = buf96; del buf96  # reuse
        buf262 = buf8; del buf8  # reuse
        buf259 = reinterpret_tensor(buf262, (440, 420), (420, 1), 0)  # alias
        buf260 = reinterpret_tensor(buf262, (440, 420), (420, 1), 184800)  # alias
        buf261 = reinterpret_tensor(buf262, (440, 420), (420, 1), 369600)  # alias
        buf272 = buf209; del buf209  # reuse
        buf269 = reinterpret_tensor(buf272, (440, 420), (420, 1), 0)  # alias
        buf270 = reinterpret_tensor(buf272, (440, 420), (420, 1), 184800)  # alias
        buf271 = reinterpret_tensor(buf272, (440, 420), (420, 1), 369600)  # alias
        buf281 = buf200; del buf200  # reuse
        buf278 = reinterpret_tensor(buf281, (440, 420), (420, 1), 0)  # alias
        buf279 = reinterpret_tensor(buf281, (440, 420), (420, 1), 184800)  # alias
        buf280 = reinterpret_tensor(buf281, (440, 420), (420, 1), 369600)  # alias
        # Topologically Sorted Source Nodes: [mul_669, add_496, px_1, nan_to_num_6, sub_74, floor_2, bx_1, mul_671, add_497, sub_73, py_1, nan_to_num_7, sub_75, floor_3, by_1, all_14, gt_53, and__83, abs_44, le_10, all_15, and__84, ix_4, ge_20, lt_14, and__88, iy_4, ge_21, lt_15, sy_4, sx_4, getitem_666, double_32, x_6, truediv_182, mul_678, sub_82, mul_680, double_33, y_6, truediv_183, mul_679, sub_83, mul_681, add_504, double_34, mul_682, add_505, ones_like_20, mul_683, t_126, mul_692, mul_693, add_513, mul_694, add_514, mul_695, t_129, abs_45, gt_54, where_42, truediv_184, mul_696, mul_684, mul_685, add_507, mul_686, add_508, mul_687, t_127, truediv_185, mul_697, add_516, mul_688, mul_689, add_510, mul_690, add_511, mul_691, t_128, truediv_186, mul_698, add_517, truediv_187, mul_699, t_130, mul_708, mul_709, add_525, mul_710, add_526, mul_711, add_527, abs_46, gt_55, where_43, truediv_188, mul_700, mul_701, add_519, mul_702, add_520, mul_703, t_131, truediv_189, mul_704, mul_705, add_522, mul_706, add_523, mul_707, t_132, truediv_190, add_528, truediv_191, mul_712, sub_84, mul_714, truediv_192, mul_713, sub_85, mul_715, add_529, double_35, mul_716, add_530, ones_like_21, mul_717, t_133, mul_726, mul_727, add_538, mul_728, add_539, mul_729, t_136, abs_47, gt_56, where_44, truediv_193, mul_730, mul_718, mul_719, add_532, mul_720, add_533, mul_721, t_134, truediv_194, mul_731, add_541, mul_722, mul_723, add_535, mul_724, add_536, mul_725, t_135, truediv_195, mul_732, add_542, truediv_196, mul_733, t_137, mul_742, mul_743, add_550, mul_744, add_551, mul_745, add_552, abs_48, gt_57, where_45, truediv_197, mul_734, mul_735, add_544, mul_736, add_545, mul_737, t_138, truediv_198, mul_738, mul_739, add_547, mul_740, add_548, mul_741, t_139, truediv_199, truediv_200, mul_746, sub_87, mul_748, add_553, truediv_201, mul_747, sub_88, mul_749, add_554, double_36, mul_750, add_555, ones_like_22, mul_751, t_140, mul_760, mul_761, add_563, mul_762, add_564, mul_763, t_143, abs_49, gt_58, where_46, truediv_202, mul_764, mul_752, mul_753, add_557, mul_754, add_558, mul_755, t_141, truediv_203, mul_765, add_566, mul_756, mul_757, add_560, mul_758, add_561, mul_759, t_142, truediv_204, mul_766, add_567, truediv_205, mul_767, t_144, mul_776, mul_777, add_575, mul_778, add_576, mul_779, add_577, abs_50, gt_59, where_47, truediv_206, mul_768, mul_769, add_569, mul_770, add_570, mul_771, t_145, truediv_207, mul_772, mul_773, add_572, mul_774, add_573, mul_775, t_146, truediv_208], Original ATen: [aten.mul, aten.add, aten.nan_to_num, aten.sub, aten.floor, aten._to_copy, aten.rsub, aten.all, aten.gt, aten.bitwise_and, aten.abs, aten.le, aten.ge, aten.lt, aten.clamp, aten.index, aten.div, aten.ones_like, aten.scalar_tensor, aten.where]
        stream0 = get_raw_stream(0)
        triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_div_floor_ge_gt_index_le_lt_mul_nan_to_num_ones_like_rsub_scalar_tensor_sub_where_9.run(buf245, buf221, buf220, arg3_1, arg0_1, arg4_1, buf246, buf248, buf249, buf250, buf252, buf253, buf259, buf260, buf261, buf269, buf270, buf271, buf278, buf279, buf280, 184800, stream=stream0)
        del buf245
        buf244 = buf45; del buf45  # reuse
        buf247 = buf26; del buf26  # reuse
        buf263 = empty_strided_cuda((440, 420), (420, 1), torch.bool)
        buf282 = buf203; del buf203  # reuse
        buf288 = empty_strided_cuda((440, 420), (420, 1), torch.float32)
        buf251 = buf248; del buf248  # reuse
        buf375 = empty_strided_cuda((440, 420), (420, 1), torch.bool)
        buf380 = buf54; del buf54  # reuse
        buf379 = buf53; del buf53  # reuse
        buf378 = buf375; del buf375  # reuse
        buf389 = buf190; del buf190  # reuse
        buf386 = reinterpret_tensor(buf389, (440, 420), (420, 1), 0)  # alias
        buf387 = reinterpret_tensor(buf389, (440, 420), (420, 1), 184800)  # alias
        buf388 = reinterpret_tensor(buf389, (440, 420), (420, 1), 369600)  # alias
        buf399 = buf167; del buf167  # reuse
        buf396 = reinterpret_tensor(buf399, (440, 420), (420, 1), 0)  # alias
        buf397 = reinterpret_tensor(buf399, (440, 420), (420, 1), 184800)  # alias
        buf398 = reinterpret_tensor(buf399, (440, 420), (420, 1), 369600)  # alias
        buf408 = buf158; del buf158  # reuse
        buf405 = reinterpret_tensor(buf408, (440, 420), (420, 1), 0)  # alias
        buf406 = reinterpret_tensor(buf408, (440, 420), (420, 1), 184800)  # alias
        buf407 = reinterpret_tensor(buf408, (440, 420), (420, 1), 369600)  # alias
        # Topologically Sorted Source Nodes: [tw_1, mul_669, add_496, px_1, nan_to_num_6, sub_74, floor_2, bx_1, mul_671, add_497, sub_73, py_1, nan_to_num_7, sub_75, floor_3, by_1, sub_69, norm_19, sub_72, norm_20, fp_5, isfinite_19, and__81, gt_51, valid_5, ge_19, and__85, le_11, and__86, isfinite_21, all_16, projvalid_1, and__96, and__89, inside_4, and__97, getitem_666, isfinite_22, ge_22, and__91, lt_16, and__92, isfinite_23, all_17, and__93, sub_86, norm_22, sub_89, norm_23, fp_6, sw_4, sub_91, delta_4, and__147, ix_7, ge_32, lt_23, and__139, iy_7, ge_33, and__140, lt_24, inside_7, and__148, sy_7, sx_7, getitem_978, double_47, x_9, truediv_275, mul_996, sub_118, mul_998, double_48, y_9, truediv_276, mul_997, sub_119, mul_999, add_741, double_49, mul_1000, add_742, ones_like_29, mul_1001, t_189, mul_1010, mul_1011, add_750, mul_1012, add_751, mul_1013, t_192, abs_66, gt_81, where_63, truediv_277, mul_1014, mul_1002, mul_1003, add_744, mul_1004, add_745, mul_1005, t_190, truediv_278, mul_1015, add_753, mul_1006, mul_1007, add_747, mul_1008, add_748, mul_1009, t_191, truediv_279, mul_1016, add_754, truediv_280, mul_1017, t_193, mul_1026, mul_1027, add_762, mul_1028, add_763, mul_1029, add_764, abs_67, gt_82, where_64, truediv_281, mul_1018, mul_1019, add_756, mul_1020, add_757, mul_1021, t_194, truediv_282, mul_1022, mul_1023, add_759, mul_1024, add_760, mul_1025, t_195, truediv_283, add_765, truediv_284, mul_1030, sub_120, mul_1032, truediv_285, mul_1031, sub_121, mul_1033, add_766, double_50, mul_1034, add_767, ones_like_30, mul_1035, t_196, mul_1044, mul_1045, add_775, mul_1046, add_776, mul_1047, t_199, abs_68, gt_83, where_65, truediv_286, mul_1048, mul_1036, mul_1037, add_769, mul_1038, add_770, mul_1039, t_197, truediv_287, mul_1049, add_778, mul_1040, mul_1041, add_772, mul_1042, add_773, mul_1043, t_198, truediv_288, mul_1050, add_779, truediv_289, mul_1051, t_200, mul_1060, mul_1061, add_787, mul_1062, add_788, mul_1063, add_789, abs_69, gt_84, where_66, truediv_290, mul_1052, mul_1053, add_781, mul_1054, add_782, mul_1055, t_201, truediv_291, mul_1056, mul_1057, add_784, mul_1058, add_785, mul_1059, t_202, truediv_292, truediv_293, mul_1064, sub_123, mul_1066, add_790, truediv_294, mul_1065, sub_124, mul_1067, add_791, double_51, mul_1068, add_792, ones_like_31, mul_1069, t_203, mul_1078, mul_1079, add_800, mul_1080, add_801, mul_1081, t_206, abs_70, gt_85, where_67, truediv_295, mul_1082, mul_1070, mul_1071, add_794, mul_1072, add_795, mul_1073, t_204, truediv_296, mul_1083, add_803, mul_1074, mul_1075, add_797, mul_1076, add_798, mul_1077, t_205, truediv_297, mul_1084, add_804, truediv_298, mul_1085, t_207, mul_1094, mul_1095, add_812, mul_1096, add_813, mul_1097, add_814, abs_71, gt_86, where_68, truediv_299, mul_1086, mul_1087, add_806, mul_1088, add_807, mul_1089, t_208, truediv_300, mul_1090, mul_1091, add_809, mul_1092, add_810, mul_1093, t_209, truediv_301], Original ATen: [aten._to_copy, aten.mul, aten.add, aten.nan_to_num, aten.sub, aten.floor, aten.rsub, aten.linalg_vector_norm, aten.maximum, aten.eq, aten.abs, aten.ne, aten.bitwise_and, aten.gt, aten.ge, aten.le, aten.all, aten.index, aten.lt, aten.clamp, aten.div, aten.ones_like, aten.scalar_tensor, aten.where]
        stream0 = get_raw_stream(0)
        triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_div_eq_floor_ge_gt_index_le_linalg_vector_norm_lt_maximum_mul_nan_to_num_ne_ones_like_rsub_scalar_tensor_sub_where_10.run(buf251, buf378, buf234, buf17, buf243, buf252, buf253, arg0_1, buf262, buf272, buf281, buf225, buf246, buf220, buf221, buf249, buf250, arg3_1, arg4_1, buf244, buf247, buf263, buf282, buf288, buf380, buf379, buf386, buf387, buf388, buf396, buf397, buf398, buf405, buf406, buf407, 184800, stream=stream0)
        del buf259
        del buf260
        del buf261
        del buf269
        del buf270
        del buf271
        del buf278
        del buf279
        del buf280
        buf291 = buf250; del buf250  # reuse
        buf296 = buf181; del buf181  # reuse
        buf333 = buf249; del buf249  # reuse
        buf338 = buf180; del buf180  # reuse
        buf295 = buf139; del buf139  # reuse
        buf337 = buf138; del buf138  # reuse
        buf294 = buf291; del buf291  # reuse
        buf336 = buf333; del buf333  # reuse
        buf305 = buf281; del buf281  # reuse
        buf302 = reinterpret_tensor(buf305, (440, 420), (420, 1), 0)  # alias
        buf303 = reinterpret_tensor(buf305, (440, 420), (420, 1), 184800)  # alias
        buf304 = reinterpret_tensor(buf305, (440, 420), (420, 1), 369600)  # alias
        buf315 = buf272; del buf272  # reuse
        buf312 = reinterpret_tensor(buf315, (440, 420), (420, 1), 0)  # alias
        buf313 = reinterpret_tensor(buf315, (440, 420), (420, 1), 184800)  # alias
        buf314 = reinterpret_tensor(buf315, (440, 420), (420, 1), 369600)  # alias
        buf324 = buf262; del buf262  # reuse
        buf321 = reinterpret_tensor(buf324, (440, 420), (420, 1), 0)  # alias
        buf322 = reinterpret_tensor(buf324, (440, 420), (420, 1), 184800)  # alias
        buf323 = reinterpret_tensor(buf324, (440, 420), (420, 1), 369600)  # alias
        buf347 = buf243; del buf243  # reuse
        buf344 = reinterpret_tensor(buf347, (440, 420), (420, 1), 0)  # alias
        buf345 = reinterpret_tensor(buf347, (440, 420), (420, 1), 184800)  # alias
        buf346 = reinterpret_tensor(buf347, (440, 420), (420, 1), 369600)  # alias
        buf357 = buf234; del buf234  # reuse
        buf354 = reinterpret_tensor(buf357, (440, 420), (420, 1), 0)  # alias
        buf355 = reinterpret_tensor(buf357, (440, 420), (420, 1), 184800)  # alias
        buf356 = reinterpret_tensor(buf357, (440, 420), (420, 1), 369600)  # alias
        buf366 = buf148; del buf148  # reuse
        buf363 = reinterpret_tensor(buf366, (440, 420), (420, 1), 0)  # alias
        buf364 = reinterpret_tensor(buf366, (440, 420), (420, 1), 184800)  # alias
        buf365 = reinterpret_tensor(buf366, (440, 420), (420, 1), 369600)  # alias
        buf283 = buf251; del buf251  # reuse
        buf287 = empty_strided_cuda((440, 420), (420, 1), torch.float32)
        buf329 = empty_strided_cuda((440, 420), (420, 1), torch.float32)
        # Topologically Sorted Source Nodes: [mul_669, add_496, px_1, nan_to_num_6, sub_74, floor_2, bx_1, mul_671, add_497, sub_73, py_1, nan_to_num_7, sub_75, floor_3, by_1, isfinite_19, and__81, gt_51, valid_5, ge_19, and__85, le_11, and__86, projvalid_1, isfinite_24, and__94, gt_60, valid_6, and__98, getitem_768, getitem_769, eq_4, all_18, good_8, getitem_766, getitem_767, sub_90, rough_4, and__113, ix_5, ge_24, lt_17, and__105, iy_5, ge_25, and__106, lt_18, inside_5, and__114, sy_5, sx_5, getitem_770, double_37, x_7, truediv_213, mul_784, sub_94, mul_786, double_38, y_7, truediv_214, mul_785, sub_95, mul_787, add_583, double_39, mul_788, add_584, ones_like_23, mul_789, t_147, mul_798, mul_799, add_592, mul_800, add_593, mul_801, t_150, abs_52, gt_63, where_49, truediv_215, mul_802, mul_790, mul_791, add_586, mul_792, add_587, mul_793, t_148, truediv_216, mul_803, add_595, mul_794, mul_795, add_589, mul_796, add_590, mul_797, t_149, truediv_217, mul_804, add_596, truediv_218, mul_805, t_151, mul_814, mul_815, add_604, mul_816, add_605, mul_817, add_606, abs_53, gt_64, where_50, truediv_219, mul_806, mul_807, add_598, mul_808, add_599, mul_809, t_152, truediv_220, mul_810, mul_811, add_601, mul_812, add_602, mul_813, t_153, truediv_221, add_607, truediv_222, mul_818, sub_96, mul_820, truediv_223, mul_819, sub_97, mul_821, add_608, double_40, mul_822, add_609, ones_like_24, mul_823, t_154, mul_832, mul_833, add_617, mul_834, add_618, mul_835, t_157, abs_54, gt_65, where_51, truediv_224, mul_836, mul_824, mul_825, add_611, mul_826, add_612, mul_827, t_155, truediv_225, mul_837, add_620, mul_828, mul_829, add_614, mul_830, add_615, mul_831, t_156, truediv_226, mul_838, add_621, truediv_227, mul_839, t_158, mul_848, mul_849, add_629, mul_850, add_630, mul_851, add_631, abs_55, gt_66, where_52, truediv_228, mul_840, mul_841, add_623, mul_842, add_624, mul_843, t_159, truediv_229, mul_844, mul_845, add_626, mul_846, add_627, mul_847, t_160, truediv_230, truediv_231, mul_852, sub_99, mul_854, add_632, truediv_232, mul_853, sub_100, mul_855, add_633, double_41, mul_856, add_634, ones_like_25, mul_857, t_161, mul_866, mul_867, add_642, mul_868, add_643, mul_869, t_164, abs_56, gt_67, where_53, truediv_233, mul_870, mul_858, mul_859, add_636, mul_860, add_637, mul_861, t_162, truediv_234, mul_871, add_645, mul_862, mul_863, add_639, mul_864, add_640, mul_865, t_163, truediv_235, mul_872, add_646, truediv_236, mul_873, t_165, mul_882, mul_883, add_654, mul_884, add_655, mul_885, add_656, abs_57, gt_68, where_54, truediv_237, mul_874, mul_875, add_648, mul_876, add_649, mul_877, t_166, truediv_238, mul_878, mul_879, add_651, mul_880, add_652, mul_881, t_167, truediv_239, getitem_870, getitem_871, sub_102, rough_5, and__130, ix_6, ge_28, lt_20, and__122, iy_6, ge_29, and__123, lt_21, inside_6, and__131, sy_6, sx_6, getitem_874, double_42, x_8, truediv_244, mul_890, sub_106, mul_892, double_43, y_8, truediv_245, mul_891, sub_107, mul_893, add_662, double_44, mul_894, add_663, ones_like_26, mul_895, t_168, mul_904, mul_905, add_671, mul_906, add_672, mul_907, t_171, abs_59, gt_72, where_56, truediv_246, mul_908, mul_896, mul_897, add_665, mul_898, add_666, mul_899, t_169, truediv_247, mul_909, add_674, mul_900, mul_901, add_668, mul_902, add_669, mul_903, t_170, truediv_248, mul_910, add_675, truediv_249, mul_911, t_172, mul_920, mul_921, add_683, mul_922, add_684, mul_923, add_685, abs_60, gt_73, where_57, truediv_250, mul_912, mul_913, add_677, mul_914, add_678, mul_915, t_173, truediv_251, mul_916, mul_917, add_680, mul_918, add_681, mul_919, t_174, truediv_252, add_686, truediv_253, mul_924, sub_108, mul_926, truediv_254, mul_925, sub_109, mul_927, add_687, double_45, mul_928, add_688, ones_like_27, mul_929, t_175, mul_938, mul_939, add_696, mul_940, add_697, mul_941, t_178, abs_61, gt_74, where_58, truediv_255, mul_942, mul_930, mul_931, add_690, mul_932, add_691, mul_933, t_176, truediv_256, mul_943, add_699, mul_934, mul_935, add_693, mul_936, add_694, mul_937, t_177, truediv_257, mul_944, add_700, truediv_258, mul_945, t_179, mul_954, mul_955, add_708, mul_956, add_709, mul_957, add_710, abs_62, gt_75, where_59, truediv_259, mul_946, mul_947, add_702, mul_948, add_703, mul_949, t_180, truediv_260, mul_950, mul_951, add_705, mul_952, add_706, mul_953, t_181, truediv_261, truediv_262, mul_958, sub_111, mul_960, add_711, truediv_263, mul_959, sub_112, mul_961, add_712, double_46, mul_962, add_713, ones_like_28, mul_963, t_182, mul_972, mul_973, add_721, mul_974, add_722, mul_975, t_185, abs_63, gt_76, where_60, truediv_264, mul_976, mul_964, mul_965, add_715, mul_966, add_716, mul_967, t_183, truediv_265, mul_977, add_724, mul_968, mul_969, add_718, mul_970, add_719, mul_971, t_184, truediv_266, mul_978, add_725, truediv_267, mul_979, t_186, mul_988, mul_989, add_733, mul_990, add_734, mul_991, add_735, abs_64, gt_77, where_61, truediv_268, mul_980, mul_981, add_727, mul_982, add_728, mul_983, t_187, truediv_269, mul_984, mul_985, add_730, mul_986, add_731, mul_987, t_188, truediv_270], Original ATen: [aten.mul, aten.add, aten.nan_to_num, aten.sub, aten.floor, aten._to_copy, aten.rsub, aten.eq, aten.abs, aten.ne, aten.bitwise_and, aten.gt, aten.ge, aten.le, aten.index, aten.all, aten.lt, aten.clamp, aten.div, aten.ones_like, aten.scalar_tensor, aten.where]
        stream0 = get_raw_stream(0)
        triton_poi_fused__to_copy_abs_add_all_bitwise_and_clamp_div_eq_floor_ge_gt_index_le_lt_mul_nan_to_num_ne_ones_like_rsub_scalar_tensor_sub_where_11.run(buf294, buf336, buf283, buf220, buf221, buf225, buf244, buf246, buf247, arg3_1, arg0_1, arg4_1, buf263, buf282, buf252, buf253, arg8_1, arg1_1, arg2_1, arg7_1, buf296, buf338, buf295, buf337, buf302, buf303, buf304, buf312, buf313, buf314, buf321, buf322, buf323, buf344, buf345, buf346, buf354, buf355, buf356, buf363, buf364, buf365, buf287, buf329, 184800, stream=stream0)
        del arg3_1
        del arg4_1
        del buf220
        del buf221
        del buf225
        del buf246
        del buf247
        del buf263
        del buf282
        buf410 = buf378; del buf378  # reuse
        buf326 = buf294; del buf294  # reuse
        buf368 = buf336; del buf336  # reuse
        buf369 = empty_strided_cuda((440, 420), (420, 1), torch.float32)
        buf411 = empty_strided_cuda((440, 420), (420, 1), torch.float32)
        buf285 = empty_strided_cuda((440, 420), (420, 1), torch.float32)
        buf327 = empty_strided_cuda((440, 420), (420, 1), torch.float32)
        buf289 = buf285; del buf285  # reuse
        buf331 = buf327; del buf327  # reuse
        buf373 = buf369; del buf369  # reuse
        buf415 = buf411; del buf411  # reuse
        # Topologically Sorted Source Nodes: [tw_1, tn_2, tnlen_1, gt_61, and__100, sn_8, snlen_4, gt_62, and__101, clamp_min_6, tn_3, clamp_min_8, sn_9, mul_780, dot_4, ge_23, and__102, le_12, and__103, tf_1, mul_673, tolerance_1, le_13, good_9, sub_92, truediv_210, clamp_22, truediv_211, sub_93, clamp_23, mul_781, neg_4, truediv_212, exp_4, quality_4, where_48, getitem_770, isfinite_25, ge_26, and__108, lt_19, and__109, isfinite_26, all_19, and__110, sub_98, norm_26, sub_101, norm_27, fp_7, isfinite_27, and__111, gt_69, valid_7, and__115, getitem_872, getitem_873, eq_5, all_20, good_10, gt_70, and__117, sn_10, snlen_5, gt_71, and__118, clamp_min_9, sn_11, mul_886, dot_5, ge_27, and__119, le_14, and__120, sw_5, sub_103, delta_5, le_15, good_11, sub_104, truediv_241, clamp_27, truediv_242, sub_105, clamp_28, mul_887, neg_5, truediv_243, exp_5, quality_5, where_55, getitem_874, isfinite_28, ge_30, and__125, lt_22, and__126, isfinite_29, all_21, and__127, sub_110, norm_30, sub_113, norm_31, fp_8, isfinite_30, and__128, gt_78, valid_8, and__132, getitem_976, getitem_977, eq_6, all_22, good_12, gt_79, and__134, sn_12, snlen_6, gt_80, and__135, clamp_min_10, sn_13, mul_992, dot_6, ge_31, and__136, getitem_974, getitem_975, sub_114, rough_6, le_16, and__137, sw_6, sub_115, delta_6, le_17, good_13, sub_116, truediv_272, clamp_32, truediv_273, sub_117, clamp_33, mul_993, neg_6, truediv_274, exp_6, quality_6, where_62, getitem_978, isfinite_31, ge_34, and__142, lt_25, and__143, isfinite_32, all_23, and__144, sub_122, norm_34, sub_125, norm_35, fp_9, isfinite_33, and__145, gt_87, valid_9, and__149, getitem_1080, getitem_1081, eq_7, all_24, good_14, gt_88, and__151, sn_14, snlen_7, gt_89, and__152, clamp_min_11, sn_15, mul_1098, dot_7, ge_35, and__153, getitem_1078, getitem_1079, sub_126, rough_7, le_18, and__154, sw_7, sub_127, delta_7, le_19, good_15, sub_128, truediv_303, clamp_37, truediv_304, sub_129, clamp_38, mul_1099, neg_7, truediv_305, exp_7, quality_7, where_69], Original ATen: [aten._to_copy, aten.index, aten.linalg_vector_norm, aten.gt, aten.bitwise_and, aten.clamp_min, aten.div, aten.mul, aten.sum, aten.ge, aten.le, aten.sub, aten.clamp, aten.rsub, aten.neg, aten.exp, aten.scalar_tensor, aten.where, aten.eq, aten.abs, aten.ne, aten.lt, aten.all, aten.maximum]
        stream0 = get_raw_stream(0)
        triton_poi_fused__to_copy_abs_all_bitwise_and_clamp_clamp_min_div_eq_exp_ge_gt_index_le_linalg_vector_norm_lt_maximum_mul_ne_neg_rsub_scalar_tensor_sub_sum_where_12.run(buf410, buf326, buf368, buf289, buf331, buf373, buf415, buf357, buf347, buf366, buf17, buf379, buf380, arg0_1, buf389, buf399, buf408, arg8_1, arg1_1, arg2_1, buf337, buf338, arg7_1, buf295, buf296, buf305, buf315, buf324, arg6_1, buf252, buf253, buf283, buf287, buf288, buf244, buf329, 184800, stream=stream0)
        del arg0_1
        del arg1_1
        del arg2_1
        del arg6_1
        del arg7_1
        del arg8_1
        del buf17
        del buf244
        del buf252
        del buf253
        del buf283
        del buf287
        del buf288
        del buf295
        del buf296
        del buf302
        del buf303
        del buf304
        del buf305
        del buf312
        del buf313
        del buf314
        del buf315
        del buf321
        del buf322
        del buf323
        del buf324
        del buf326
        del buf329
        del buf337
        del buf338
        del buf344
        del buf345
        del buf346
        del buf347
        del buf354
        del buf355
        del buf356
        del buf357
        del buf363
        del buf364
        del buf365
        del buf366
        del buf368
        del buf379
        del buf380
        del buf386
        del buf387
        del buf388
        del buf389
        del buf396
        del buf397
        del buf398
        del buf399
        del buf405
        del buf406
        del buf407
        del buf408
        del buf410
        buf416 = empty_strided_cuda((880, 420), (420, 1), torch.float32)
        # Topologically Sorted Source Nodes: [stack_34], Original ATen: [aten.stack]
        stream0 = get_raw_stream(0)
        triton_poi_fused_stack_13.run(buf25, buf90, buf91, buf132, buf133, buf174, buf175, buf216, buf224, buf289, buf290, buf331, buf332, buf373, buf374, buf415, buf416, 369600, stream=stream0)
        del buf132
        del buf133
        del buf174
        del buf175
        del buf216
        del buf224
        del buf25
        del buf289
        del buf290
        del buf331
        del buf332
        del buf373
        del buf374
        del buf415
        del buf90
        del buf91
    return (reinterpret_tensor(buf416, (1, 2, 1, 440, 420), (369600, 184800, 184800, 420, 1), 0), )


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = rand_strided((2, 1, 1760, 1680), (59136000, 1, 1680, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((440, 420), (420, 1), device='cuda:0', dtype=torch.int64)
    arg2_1 = rand_strided((440, 420), (420, 1), device='cuda:0', dtype=torch.int64)
    arg3_1 = rand_strided((2, 4, 4), (16, 4, 1), device='cuda:0', dtype=torch.float64)
    arg4_1 = rand_strided((2, 4, 4), (16, 4, 1), device='cuda:0', dtype=torch.float64)
    arg5_1 = rand_strided((2, 4, 4), (16, 4, 1), device='cuda:0', dtype=torch.float64)
    arg6_1 = rand_strided((2, 3, 1760, 1680), (59136000, 1, 5040, 3), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((2, 4, 1760, 1680), (59136000, 1, 6720, 4), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((2, 2, 1760, 1680), (59136000, 1, 3360, 2), device='cuda:0', dtype=torch.int32)
    fn = lambda: call([arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1])
    return print_performance(fn, times=times, repeat=repeat)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)

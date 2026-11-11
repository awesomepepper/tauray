from pathlib import Path
import json,csv
P=Path(__file__).resolve().parent
d=json.loads((P/"results/summary.json").read_text())
assert d["complete"]
r=d["results"]
names=("h4-h2-narrow","h4-h2-wide","h4-h4-narrow","h4-h4-wide")
labels=("SCF H4→H2 / 原画布","SCF H4→H2 / WideCanvas",
        "SCF H4→H4 / 原画布","SCF H4→H4 / WideCanvas")
ratio=2704/1680
def ms(name,scope,execution):
    return r[name]["timings"][scope][execution]["mean_of_scene_medians_ms"]
def growth(a,b):return (b/a-1)*100
lines=[
    "SCF 中央画布扩宽的计算量与 GPU 耗时 / 2026-10-20",
    "",
    "原画布1680×1760，宽画布2704×1760；面积增加60.9524%。",
    "同一 A6000、相同 SCF-on epoch2000 权重、batch1双目、NCHW FP16，几何计算FP32。",
    "bathroom、modern-hall、living-room 各1个旧姿态新噪声样本，双眼。",
    "每项8次预热、3组交错顺序×10次计时；表格为3个场景各自中位数的算术平均。",
    "Graph为CUDA Graph replay，非torch.compile、非原生OIDN；所有前向关闭debug。",
    "只在测试副本中预先创建固定画布比例常量，原训练源码未修改，输出一致性检查已通过。",
    "",
    "| 方法 | 卷积 GMAC/双目帧 | 前向 eager ms | 前向 Graph ms | GPU流程 eager ms | GPU流程 Graph ms | 流程Graph P95 ms |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
rows=[]
for name,label in zip(names,labels):
    row=[label,r[name]["gmac"],ms(name,"core","eager"),ms(name,"core","graph"),
         ms(name,"pipeline","eager"),ms(name,"pipeline","graph"),
         r[name]["timings"]["pipeline"]["graph"]["pooled_p95_ms"]]
    rows.append(row)
    lines.append("| "+row[0]+" | "+" | ".join(f"{v:.3f}" for v in row[1:])+" |")
lines += ["","扩宽增幅："]
effects={}
for arch in ("h4-h2","h4-h4"):
    narrow,wide=arch+"-narrow",arch+"-wide"
    effects[arch]=dict(conv_mac_percent=growth(r[narrow]["gmac"],r[wide]["gmac"]),
        **{f"{scope}_{exe}_percent":growth(ms(narrow,scope,exe),ms(wide,scope,exe))
           for scope in ("core","pipeline") for exe in ("eager","graph")})
    lines.append(arch+": "+json.dumps(effects[arch],ensure_ascii=False))
groups=r["h4-h2-narrow"]["groups_gmac"]
center=groups["center_fusion"]+groups["center_trunk"]
lines += [
    "",
    "原画布按模块卷积GMAC："+json.dumps(groups,ensure_ascii=False),
    f"随中央画布扩大的卷积占原整网卷积 {center/r['h4-h2-narrow']['gmac']*100:.4f}%。",
    f"因此理论整网卷积增幅=(2704/1680-1)×该占比={center/r['h4-h2-narrow']['gmac']*(ratio-1)*100:.4f}%。",
    "",
    "卷积MAC不包含偏置、激活、采样和内存流量；按1MAC=2FLOPs换算仅为卷积FLOPs。",
    "GPU前向实测包含所有卷积、splat/scatter、gather、上采样、融合、逐元素、类型转换和设备内存访问。",
    "GPU流程另外包含GPU上的PU输入处理/辅助特征打包/逆PU和曝光还原。",
    "不包括文件IO、CPU自动曝光、CPU/GPU拷贝、由深度相机生成几何映射、显示色调映射。",
    "固定几何已驻留GPU；因此这些不是渲染器集成后的完整帧延迟。",
    "未用Nsight计量实际DRAM字节量；不把内存流量冒充FLOPs。原始逐次计时、时钟遥测和协议均保留。",
]
(P/"RESULTS.txt").write_text("\n".join(lines)+"\n")
with (P/"results.csv").open("w") as f:
    w=csv.writer(f)
    w.writerow(["method","conv_gmac","core_eager_ms","core_graph_ms","pipeline_eager_ms","pipeline_graph_ms","pipeline_graph_p95_ms"])
    w.writerows(rows)
(P/"effects.json").write_text(json.dumps(effects,indent=2)+"\n")
print("\n".join(lines))

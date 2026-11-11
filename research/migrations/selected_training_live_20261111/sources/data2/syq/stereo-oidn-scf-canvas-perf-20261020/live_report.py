"""Report measured completed-frame latency, never a sum of independent runs."""
from pathlib import Path
import json,statistics,sys,hashlib
import numpy as np
P=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text())
def lines(p):return [json.loads(x) for x in Path(p).read_text().splitlines()]
def stats(values):
    return dict(median_ms=float(np.median(values)),mean_ms=float(np.mean(values)),
                p95_ms=float(np.percentile(values,95)),min_ms=float(min(values)),
                max_ms=float(max(values)),n=len(values))
def main():
    assert read(P/"live-nchw-complete.json")["complete"]
    tasks=read(P/"live-nchw-tasks.json")
    profile=read("/data2/syq/stereo-oidn-quest3-d1-small-v1/config/renderer.json")
    results=[]
    for t in tasks:
        root=P/"live"/t["name"]
        command=read(root/"command.json")["command"]
        expected=next(s["path"] for s in profile["scenes"]
                      if s["scene_family"]==t["scene"] and s["pose_id"]=="p00")
        assert command[-1]==expected,(t["name"],command[-1],expected)
        assert read(root/"complete.json")["complete"]
        rows=lines(root/"frame-timing.jsonl")
        assert [r["frame"] for r in rows]==list(range(40))
        rows=rows[10:]
        out={k:t[k] for k in ("name","scene","case")}
        out["completed_frame"]=stats([r["completed_frame_ms"] for r in rows])
        if t["case"]!="none":
            assert read(root/"input-layout.json")["nchw_contiguous"]
            worker=lines(root/"worker.jsonl")
            assert len(worker)==40 and read(root/"worker-complete.json")["success"]
            worker=worker[10:]
            out["worker"]={key:stats([r[key] for r in worker]) for key in worker[0] if key!="frame"}
        out["raw_frame_ms"]=[r["completed_frame_ms"] for r in rows]
        results.append(out)
    cases=("none","h4-h2-narrow","h4-h2-wide","h4-h4-narrow","h4-h4-wide")
    summaries={}
    for case in cases:
        rows=[r for r in results if r["case"]==case]
        summary=dict(mean_scene_median_ms=float(np.mean([r["completed_frame"]["median_ms"] for r in rows])),
                     pooled_p95_ms=float(np.percentile([v for r in rows for v in r["raw_frame_ms"]],95)))
        if case!="none":
            summary["network_mean_scene_median_ms"]=float(np.mean([r["worker"]["network_gpu_ms"]["median_ms"] for r in rows]))
            summary["preparation_mean_scene_median_ms"]=float(np.mean([r["worker"]["prepare_gpu_ms"]["median_ms"] for r in rows]))
            summary["worker_wall_mean_scene_median_ms"]=float(np.mean([r["worker"]["worker_wall_ms"]["median_ms"] for r in rows]))
        summaries[case]=summary
    protocol=read(P/"live-nchw-protocol.json")
    final_hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in protocol["files"]}
    changed=[p for p in final_hashes if final_hashes[p]!=protocol["files"][p]]
    assert not changed,changed
    report=dict(complete=True,scope=protocol,results=results,summaries=summaries,
        final_source_hashes=final_hashes,
        source_note="Final report uses repeated explicit NCHW model cases, with unchanged renderer-only baselines. The native-layout first pass is retained separately. All executed scene paths were verified against exact scene_family/pose_id.")
    (P/"live-results.json").write_text(json.dumps(report,indent=2)+"\n")
    text=[
        "SCF 在线渲染整帧耗时实测",
        "",
        "同一 A6000 / 双眼各1680×1760 / Reuse-on / seed710101 / 固定p00 / 深度8 / spatial2。",
        "FP16 NCHW PyTorch eager；相同原SCF epoch2000权重，仅改变路由层与中央画布。",
        "每项40帧，舍弃前10帧，以下为后30帧的中位数，单位ms/双目帧。",
        "整帧：实时Stereo ReSTIR渲染→GPU共享内存→在线几何/曝光→SCF→GPU写回→linear tonemap→最终GPU图像完成。",
        "没有离线图像/NPZ输入，没有把独立耗时相加。无文件读回/磁盘输出、无显示器/头显scanout。",
        "实验性串行Linux桥接；图像零CPU拷贝，但有主机同步和进程切换，尚非优化后的部署引擎。",
        "",
        "| 场景 | 纯渲染 | H4→H2 原画布 | H4→H2 Wide | H4→H4 原画布 | H4→H4 Wide |",
        "|---|---:|---:|---:|---:|---:|"]
    for scene in ("bathroom","modern-hall","living-room"):
        row=[next(r for r in results if r["scene"]==scene and r["case"]==case) for case in cases]
        text.append("| "+scene+" | "+" | ".join(f'{r["completed_frame"]["median_ms"]:.2f}' for r in row)+" |")
    text.append("| 三场景中位数平均 | "+" | ".join(f'{summaries[k]["mean_scene_median_ms"]:.2f}' for k in cases)+" |")
    text.append("| 合并90帧P95 | "+" | ".join(f'{summaries[k]["pooled_p95_ms"]:.2f}' for k in cases)+" |")
    text+=["","在线worker分项（仅诊断，同一帧中的CUDA event或wall测量）：",
           "| 模型 | 在线准备 GPU timeline | 网络 GPU | worker wall |",
           "|---|---:|---:|---:|"]
    for case in cases[1:]:
        s=summaries[case]
        text.append(f'| {case} | {s["preparation_mean_scene_median_ms"]:.2f} | {s["network_mean_scene_median_ms"]:.2f} | {s["worker_wall_mean_scene_median_ms"]:.2f} |')
    text+=["","在线准备包括当前帧完整四tap可见性检查、H2/H4几何、官方曝光估计及PU输入打包。",
        "GPU timeline 包含同步导致的GPU空隙，不等于所有算子的纯kernel时间之和。",
        "几何移植为正确性优先的PyTorch实现，使用与离线一致的float64反投影；仍可合并核/消除冗余/缓存相机常量。",
        "两种模型保留相同的完整准备流程，未为H4单独删掉H2几何，便于控制变量。",
        "原型整帧开销不应直接预测TensorRT/原生CUDA部署；结构相对成本同时参考独立前向/Graph基准。",
        "这不是新模型质量评测：H4→H4使用同一SCF权重仅控制性能实验变量。"]
    (P/"LIVE-RESULTS.txt").write_text("\n".join(text)+"\n")
    print("\n".join(text))
if __name__=="__main__":main()

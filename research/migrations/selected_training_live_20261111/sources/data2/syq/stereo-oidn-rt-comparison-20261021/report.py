import csv,json,statistics,time
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
SCENES=('bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room','kitchen')
METHODS=('noisy','rt-balanced','rt-high','mono-ft','scf-h4-wide')
LABEL={'noisy':'Noisy / 纯渲染','rt-balanced':'原生 RT Balanced','rt-high':'原生 RT High','mono-ft':'Mono-FT','scf-h4-wide':'SCF-H4→H4 WideCanvas'}
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(s) for s in p.read_text().splitlines()]
def stats(xs):return dict(median_ms=float(np.median(xs)),mean_ms=float(np.mean(xs)),p95_ms=float(np.percentile(xs,95)),n=len(xs))
def aggregate(q,method):
    a=[v for r in q for v in r['results'][method]]
    return {k:statistics.mean(v[k] for v in a) for k in ('hdr_rmse','psnr','ssim')}
def main():
    assert read(P/'quality/complete.json')['complete']
    quality=[read(p) for layer in ('kitchen','oldnoise','newnoise','newpose') for p in sorted((P/'quality'/layer).glob('[0-9]*.json'))]
    assert len(quality)==104 and len({r['sample'] for r in quality})==104
    tasks=read(P/'tasks.json');assert len(tasks)==70
    perf={}
    for task in tasks:
        d=P/'live'/task['name'];assert read(d/'complete.json')['complete']
        f=rows(d/'frame-timing.jsonl')[16:];assert len(f)==30
        # Field name is explicitly inspected before aggregation; never substitute GPU render-only timing.
        vals=[r['completed_frame_ms'] for r in f]
        entry=dict(frame=stats(vals),frames=vals)
        if task['method']!='none':
            w=rows(d/'worker.jsonl')[16:];assert len(w)==30
            entry['worker']={k:stats([r[k] for r in w]) for k in ('prepare_gpu_ms','network_gpu_ms','inverse_write_gpu_ms','worker_wall_ms')}
        perf[task['name']]=entry
    out=[]
    for scene in SCENES:
        q=[r for r in quality if r['scene']==scene]
        assert len(q)==(32 if scene=='kitchen' else 12)
        for method in METHODS:
            case='none' if method=='noisy' else method
            a=[perf[f'perf-{scene}-{pose}-{case}'] for pose in ('p00','p08')]
            row=dict(scene=scene,method=method,pairs=len(q),**aggregate(q,method),
                frame_ms=statistics.mean(v['frame']['median_ms'] for v in a),
                frame_p95_ms=float(np.percentile([f for v in a for f in v['frames']],95)))
            if method!='noisy':
                row.update({k:statistics.mean(v['worker'][k]['median_ms'] for v in a) for k in ('prepare_gpu_ms','network_gpu_ms','worker_wall_ms')})
            out.append(row)
    for m in METHODS:
        group=[r for r in out if r['method']==m]
        out.append(dict(scene='七场景等权平均',method=m,pairs=104,**{k:statistics.mean(r[k] for r in group) for k in ('hdr_rmse','psnr','ssim','frame_ms')}))
    lines=['原生 OIDN / Mono-FT / SCF-H4→H4 WideCanvas — reuse-on 全套对比','',
        '质量：104双目样本 / 208眼图，完整重测；六个训练场景各12对（旧姿态旧噪声、旧姿态新噪声、新姿态新噪声各4对），kitchen 32对。',
        '延迟：同一 A6000，每眼1680×1760，7场景×p00/p08×5方法；各46帧，前16帧预热，后30帧计时。',
        '整帧中位数列为两个姿态各自中位数的平均；P95为两个姿态60帧合并P95。平均行对场景等权，非所有图像混合平均。',
        '质量与延迟是不同采样集：质量覆盖四类泛化条件；延迟固定两个姿态、完整实时渲染，不能把时间解释成每个质量样本的配对测量。',
        '原生 OIDN 2.5.1 CUDA RT，内置权重，hdr=true/cleanAux=true，逐眼默认自动曝光；Mono/SCF为第2000轮训练权重、共享曝光、FP16 NCHW eager。',
        '所有方法同 RGB/albedo/normal，原生 RT 直接输出HDR；Mono/SCF使用官方PU。无磁盘输出、无scanout；包括Vulkan/CUDA桥接与在线准备。',
        '原生RT优化库 vs PyTorch原型是当前实现对比，不是相同后端下的架构极限性能；SCF在线几何准备尚未优化。','',
        '| 场景 | 方法 | HDR RMSE ↓ | sRGB PSNR ↑ | sRGB SSIM ↑ | 整帧 ms ↓ | 整帧 P95 ms ↓ |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in out:
        p95=f"{r['frame_p95_ms']:.2f}" if 'frame_p95_ms' in r else '—'
        lines.append(f"| {r['scene']} | {LABEL[r['method']]} | {r['hdr_rmse']:.6f} | {r['psnr']:.4f} | {r['ssim']:.6f} | {r['frame_ms']:.2f} | {p95} |")
    (P/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    cohorts={layer:{m:aggregate([r for r in quality if r['layer']==layer],m) for m in METHODS} for layer in ('kitchen','oldnoise','newnoise','newpose')}
    (P/'results.json').write_text(json.dumps(dict(complete=True,rows=out,cohorts=cohorts,performance=perf,unix=time.time()),indent=2)+'\n')
    with (P/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in out for k in r)));w.writeheader();w.writerows(out)
if __name__=='__main__':main()

"""Append native FT to the original table without modifying original evidence."""
import csv,json,statistics,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
PRIOR=Path('/data2/syq/stereo-oidn-rt-comparison-20261021')
SCENES=('bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room','kitchen')
LABEL={'noisy':'Noisy / 纯渲染','rt-balanced':'原生 RT Balanced','rt-high':'原生 RT High','mono-ft':'Mono-FT · PyTorch',
       'mono-ft-native':'Mono-FT · 原生 RT','scf-h4-wide':'SCF-H4→H4 WideCanvas'}
def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(x) for x in p.read_text().splitlines()]
def main():
    assert read(ROOT/'quality/complete.json')['complete']
    quality=[read(p) for layer in ('kitchen','oldnoise','newnoise','newpose') for p in sorted((ROOT/'quality'/layer).glob('[0-9]*.json'))]
    assert len(quality)==104 and len({q['sample'] for q in quality})==104
    previous=read(PRIOR/'results.json');out=[];perf={}
    for scene in SCENES:
        q=[x for x in quality if x['scene']==scene];assert len(q)==(32 if scene=='kitchen' else 12)
        metrics=[v for x in q for v in x['results']['mono-ft-native']]
        poses=[]
        for pose in ('p00','p08'):
            name=f'perf-{scene}-{pose}-mono-ft-native';d=ROOT/'live'/name
            assert read(d/'complete.json')['complete']
            f=lines(d/'frame-timing.jsonl')[16:];w=lines(d/'worker.jsonl')[16:];assert len(f)==len(w)==30
            entry=dict(frames=[r['completed_frame_ms'] for r in f],worker={k:float(np.median([r[k] for r in w])) for k in ('prepare_gpu_ms','network_gpu_ms','inverse_write_gpu_ms','worker_wall_ms')})
            perf[name]=entry;poses.append(entry)
        row=dict(scene=scene,method='mono-ft-native',pairs=len(q),
            **{k:statistics.mean(v[k] for v in metrics) for k in ('hdr_rmse','psnr','ssim')},
            frame_ms=statistics.mean(float(np.median(p['frames'])) for p in poses),
            frame_p95_ms=float(np.percentile([x for p in poses for x in p['frames']],95)),
            **{k:statistics.mean(p['worker'][k] for p in poses) for k in ('prepare_gpu_ms','network_gpu_ms','worker_wall_ms')})
        oldrows=[r for r in previous['rows'] if r['scene']==scene]
        for r in oldrows:
            out.append(r)
            if r['method']=='mono-ft':out.append(row)
    group=[r for r in out if r['method']=='mono-ft-native']
    macro=dict(scene='七场景等权平均',method='mono-ft-native',pairs=104,**{k:statistics.mean(r[k] for r in group) for k in ('hdr_rmse','psnr','ssim','frame_ms')})
    for r in previous['rows']:
        if r['scene']=='七场景等权平均':
            out.append(r)
            if r['method']=='mono-ft':out.append(macro)
    text=['原生 Mono-FT 部署补测（reuse-on）','',
        '旧五项保留原始实测值；新增 Mono-FT 原生 RT。相同 A6000/分辨率/渲染器/桥接/104 对质量样本/7 场景×2 姿态计时协议。',
        'Mono-FT 两后端使用同一 epoch2000 权重、双眼共享曝光；原生 RT 内置 Balanced/High 仍用逐眼默认曝光。',
        '新增延迟为各姿态 46 帧，舍弃前16帧，保留30帧；场景值为两姿态中位数均值，P95合并60帧。',
        '整帧含渲染、准备、降噪、HDR回写和色调映射；不含磁盘输出/scanout。原生库与PyTorch是实现对比，非架构极限。','',
        '| 场景 | 方法 | HDR RMSE ↓ | sRGB PSNR ↑ | sRGB SSIM ↑ | 整帧 ms ↓ | 整帧 P95 ms ↓ |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in out:
        p95=f"{r['frame_p95_ms']:.2f}" if 'frame_p95_ms' in r else '—'
        text.append(f"| {r['scene']} | {LABEL[r['method']]} | {r['hdr_rmse']:.6f} | {r['psnr']:.4f} | {r['ssim']:.6f} | {r['frame_ms']:.2f} | {p95} |")
    (ROOT/'RESULTS-with-native-ft.txt').write_text('\n'.join(text)+'\n')
    (ROOT/'results.json').write_text(json.dumps(dict(complete=True,rows=out,new_performance=perf,previous_results=str(PRIOR/'results.json'),unix=time.time()),indent=2)+'\n')
    with (ROOT/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in out for k in r)));w.writeheader();w.writerows(out)
    print(json.dumps(macro,indent=2))
if __name__=='__main__':main()

import json,re,statistics,time,csv
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
SCENES=('bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room','kitchen')
METHODS=('noisy','rt-balanced','rt-high','mono-ft','high-ft','scf-original','scf-h2-wide','scf-h4-wide')
LABEL=dict(zip(METHODS,('Noisy','RT Balanced','RT High','Mono-FT','High-FT','SCF-OIDN (H4→H2)','SCF-H4→H2 WideCanvas','SCF-H4→H4 WideCanvas')))
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(x) for x in p.read_text().splitlines()]
def mean(xs):return statistics.mean(xs)
def vkframes(p):
    frames={};current=None
    render={'scene update','envmap','gbuffer rasterization','restir native left','restir native right','stereo restir v2.1'}
    post={'tonemap (2 viewports)','copy gbuffer'}
    for line in p.read_text().splitlines():
        match=re.match(r'FRAME (\d+):',line)
        if match:current=int(match[1]);frames[current]=dict(render_gpu_ms=0.,display_gpu_ms=0.)
        else:
            match=re.match(r'\s*\[([^]]+)\] ([0-9.]+) ms',line)
            if match and current is not None:
                name,value=match[1],float(match[2])
                if name in render:frames[current]['render_gpu_ms']+=value
                elif name in post:frames[current]['display_gpu_ms']+=value
    return frames
def main():
    assert read(P/'quality/complete.json')['complete']
    quality=[read(p) for layer in ('kitchen','oldnoise','newnoise','newpose') for p in sorted((P/'quality'/layer).glob('[0-9]*.json'))]
    assert len(quality)==104 and len({r['sample'] for r in quality})==104
    tasks=read(P/'tasks.json');assert len(tasks)==112
    perf=[]
    for task in tasks:
        d=P/'live'/task['name'];assert read(d/'complete.json')['complete']
        frames=rows(d/'frame-timing.jsonl');vk=vkframes(d/'vulkan-timing.log')
        worker=rows(d/'worker.jsonl') if task['method']!='none' else None
        assert len(frames)==46 and (worker is None or len(worker)==46)
        for r in frames[16:]:
            i=r['frame'];assert i in vk
            e=dict(scene=task['scene'],pose=task['pose'],method='noisy' if task['method']=='none' else task['method'],frame=i,
                   frame_ms=r['completed_frame_ms'],**vk[i])
            if worker:
                w=worker[i];assert w['frame']==i
                e.update({k:w[k] for k in ('prepare_gpu_ms','network_gpu_ms','inverse_write_gpu_ms','worker_wall_ms')})
            else:e.update(prepare_gpu_ms=0.,network_gpu_ms=0.,inverse_write_gpu_ms=0.,worker_wall_ms=0.)
            # Residual is explicitly NOT a directly instrumented independent stage.
            e['bridge_other_ms']=e['frame_ms']-sum(e[k] for k in ('render_gpu_ms','display_gpu_ms','prepare_gpu_ms','network_gpu_ms','inverse_write_gpu_ms'))
            perf.append(e)
    qrows=[];prows=[]
    for scene in (*SCENES,'七场景等权平均'):
        for method in METHODS:
            if scene in SCENES:
                q=[v for r in quality if r['scene']==scene for v in r['results'][method]]
                qr=dict(scene=scene,method=method,eyes=len(q),**{k:mean(v[k] for v in q) for k in ('hdr_rmse','psnr','ssim')})
                t=[r for r in perf if r['scene']==scene and r['method']==method];assert len(t)==60
                pr=dict(scene=scene,method=method,frames=len(t),**{k:mean(r[k] for r in t) for k in ('frame_ms','render_gpu_ms','prepare_gpu_ms','network_gpu_ms','inverse_write_gpu_ms','display_gpu_ms','bridge_other_ms','worker_wall_ms')},
                        frame_p95_ms=float(np.percentile([r['frame_ms'] for r in t],95)))
            else:
                q=[r for r in qrows if r['method']==method]
                qr=dict(scene=scene,method=method,eyes=208,**{k:mean(r[k] for r in q) for k in ('hdr_rmse','psnr','ssim')})
                t=[r for r in prows if r['method']==method]
                pr=dict(scene=scene,method=method,frames=420,**{k:mean(r[k] for r in t) for k in ('frame_ms','render_gpu_ms','prepare_gpu_ms','network_gpu_ms','inverse_write_gpu_ms','display_gpu_ms','bridge_other_ms','worker_wall_ms')},
                        frame_p95_ms=float(np.percentile([r['frame_ms'] for r in perf if r['method']==method],95)))
            qrows.append(qr);prows.append(pr)
    out=dict(complete=True,quality=qrows,performance=prows,frames=perf,unix=time.time())
    (P/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    for name,rs in (('quality',qrows),('performance',prows)):
        with (P/f'{name}.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
    lines=['# 七种方法 reuse-on 优化后在线评测','',
      '质量：104 双目对/208 眼图，六个已见场景各12对（旧姿态旧噪声、旧姿态新噪声、新姿态新噪声各4对），kitchen 32对。质量与性能使用不同采样集。',
      '性能：同一 RTX A6000，单眼1680×1760，七场景各p00/p08，每个方法每姿态16帧预热+30帧测量；表中阶段及整帧均为算术均值，P95另列。',
      'SCF/Mono/High-FT：PyTorch FP16 NCHW eager网络，仅准备阶段优化；SCF相机常量强制逐帧刷新，深度/可见性/曝光均逐帧重算。原生RT：OIDN2.5.1 CUDA，cleanAux=true，默认逐眼自动曝光。',
      '原生RT的执行列包含库内曝光、预处理、网络和逆变换，不能与PyTorch纯前向列直接比较。桥接/其他列为整帧减去已计时GPU阶段的残差，包含打包、解包、CPU调度、同步等，非独立测得的单一算子。',
      '整帧为真正渲染→在线降噪→写回→tonemap→GPU完成；无磁盘输出、无显示扫描。不同后端的部署实现对比，不代表各架构的极限性能。','']
    for scene in ('七场景等权平均',*SCENES):
        lines+=['## '+scene,'','### 质量','', '|方法|HDR RMSE↓|sRGB PSNR↑|sRGB SSIM↑|','|---|---:|---:|---:|']
        for r in qrows:
            if r['scene']==scene:lines.append(f"|{LABEL[r['method']]}|{r['hdr_rmse']:.6f}|{r['psnr']:.4f}|{r['ssim']:.6f}|")
        lines+=['','### 性能（ms/双目帧）','', '|方法|渲染GPU|在线准备|前向/RT执行|逆变换及写回|色调映射及拷贝|桥接/其他残差|真实整帧|整帧P95|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in prows:
            if r['scene']==scene:lines.append('|'+LABEL[r['method']]+'|'+'|'.join(f'{r[k]:.2f}' for k in ('render_gpu_ms','prepare_gpu_ms','network_gpu_ms','inverse_write_gpu_ms','display_gpu_ms','bridge_other_ms','frame_ms','frame_p95_ms'))+'|')
        lines+=['']
    (P/'RESULTS.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()

"""Publish kitchen as soon as a complete pose set exists, then replace with both poses."""
from report import P,read,rows,vkframes,METHODS,LABEL,np,mean,json,time
def main():
    poses=[pose for pose in ('p00','p08') if all((P/'live'/f'perf-kitchen-{pose}-{m}'/'complete.json').exists() for m in ('none',*METHODS[1:]))]
    assert poses
    result=[];records=[]
    for method in METHODS:
        case='none' if method=='noisy' else method;data=[]
        for pose in poses:
            d=P/'live'/f'perf-kitchen-{pose}-{case}'
            f=rows(d/'frame-timing.jsonl');vk=vkframes(d/'vulkan-timing.log')
            w=rows(d/'worker.jsonl') if case!='none' else None
            assert len(f)==46 and (w is None or len(w)==46)
            for r in f[16:]:
                i=r['frame'];v=dict(method=method,pose=pose,frame=i,frame_ms=r['completed_frame_ms'],**vk[i])
                assert v['render_gpu_ms']>0 and v['display_gpu_ms']>0
                for k in ('prepare_gpu_ms','network_gpu_ms','inverse_write_gpu_ms','worker_wall_ms'):
                    v[k]=w[i][k] if w else 0.
                v['bridge_other_ms']=v['frame_ms']-sum(v[k] for k in ('render_gpu_ms','display_gpu_ms','prepare_gpu_ms','network_gpu_ms','inverse_write_gpu_ms'))
                data.append(v)
        assert len(data)==30*len(poses)
        result.append(dict(method=method,frames=len(data),**{k:mean(v[k] for v in data) for k in ('frame_ms','render_gpu_ms','prepare_gpu_ms','network_gpu_ms','inverse_write_gpu_ms','display_gpu_ms','bridge_other_ms','worker_wall_ms')},
                      frame_p95_ms=float(np.percentile([v['frame_ms'] for v in data],95))))
        records.extend(data)
    out=dict(complete_kitchen=len(poses)==2,poses=poses,rows=result,measurements=records,unix=time.time())
    p=P/'kitchen-performance.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.replace(p)
    (P/('kitchen-performance-'+str(len(poses))+'pose.json')).write_text(json.dumps(out,indent=2)+'\n')
    lines=['# Kitchen reuse-on 优先性能结果','',f'姿态：{poses}；每姿态16帧预热+30帧测量；单眼1680×1760；同一RTX A6000；单位ms/双目帧，均值及P95。',
        'PyTorch FP16 NCHW eager，优化在线准备，相机常量每帧刷新；原生RT为OIDN2.5.1 CUDA。',
        '原生RT执行列包含内部预处理/网络/后处理；桥接其他列是整帧减去已测GPU阶段的残差，不是单独计时的算子。','',
        '|方法|渲染|在线准备|前向/RT执行|逆变换及写回|色调映射及拷贝|桥接/其他残差|真实整帧|P95|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in result:lines.append('|'+LABEL[r['method']]+'|'+'|'.join(f'{r[k]:.2f}' for k in ('render_gpu_ms','prepare_gpu_ms','network_gpu_ms','inverse_write_gpu_ms','display_gpu_ms','bridge_other_ms','frame_ms','frame_p95_ms'))+'|')
    (P/'KITCHEN-PERFORMANCE.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)
if __name__=='__main__':main()

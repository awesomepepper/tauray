"""Current six-model tables using matched-scene accepted results; no GPU work."""
import hashlib,json
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
ROOT=REPO.parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    scope=read(REPO/'research/deployments/performance-scope.json')
    entries=scope['models'];scene=scope['scene']
    assert [e['model'] for e in entries]==['scf-h1-on','scf-h2-on','scf-h4-on','scf-h8-on','scf-h16-on','rt-balanced'] and not set(scope['retired_models'])&{e['model'] for e in entries}
    full={};functional={};audit=[];reference=None
    normalized=lambda command:[x for x in command if not x.startswith(('--headless=','--timing-output='))]
    for entry in entries:
        model=entry['model'];source=ROOT/'outputs'/entry['source'];case=source/f'{scene}-p00-{model}'
        results=read(source/'results.json');assert results['complete'] and read(case/'complete.json')['complete']
        assert len((case/'worker.jsonl').read_text().splitlines())==116
        command=read(case/'command.json')
        identity=dict(inputs=read(case/'input-hashes.json'),cameras=read(case/'cameras.json'),
            command=normalized(command['command']),protocol=command['protocol'],gpu_uuid=command['gpu_uuid'],
            renderer_sha256=command['renderer_sha256'],reuse=command['reuse'])
        if reference is None:reference=identity
        assert identity==reference,(model,'different input/camera/render/timing identity')
        q=read(case/'quality.json')
        assert q.get('finite') if model=='rt-balanced' else q['quality_guard_passed']
        full[model]=next(r for r in results['fullframe'] if r['model']==model and r['scene']==scene)
        f=dict(next(r for r in results['functional'] if r['model']==model and r['scene']==scene))
        if f['unattributed_ms']:
            # Keep the observed H1 scalar copy explicit; never hide unassigned kernels.
            assert model=='scf-h1-on' and entry['source']=='scf-h1-native-opt-20261111/kitchen'
            for i in range(112,116):
                trace=read(case/f'trace-{i}.json')['traceEvents']
                activities=read(case/f'trace-{i}-attribution.json')['activities']
                extra=[v for v in activities if v['group']=='unattributed']
                assert len(extra)==1 and extra[0]['kind']=='gpu_memcpy'
                assert abs(extra[0]['ms']-0.000352)<1e-9
                copies=[v for v in trace if v.get('cat')=='gpu_memcpy' and
                        v.get('args',{}).get('correlation')==extra[0]['correlation']]
                assert len(copies)==1 and copies[0]['args']['bytes']==8
            assert abs(f['unattributed_ms']-0.000352)<1e-9
        if model=='rt-balanced':f.update(native_h8_ms=f['decode_h8_ms'],native_h4_ms=f['decode_h4_ms'],join_h2_ms=0)
        functional[model]=f
        audit.append(dict(**entry,scene=scene,source_result_sha256=sha(source/'results.json'),
            reused=True,quality_passed=True,matched_identity=True))
    models=[e['model'] for e in entries];labels=[e['label'] for e in entries]
    def table(rows):
        lines=['| 阶段 | '+' | '.join(labels)+' |','|---|'+'---:|'*len(models)]
        for label,values in rows:
            lines.append('| '+label+' | '+' | '.join(v if isinstance(v,str) else f'{v:.3f}' for v in values)+' |')
        return '\n'.join(lines)
    rows=[(label,[full[m][k] for m in models]) for label,k in [('渲染','render_ms'),('API 外部在线准备','prepare_ms'),
        ('网络前向／RT 执行','forward_or_rt_api_ms'),('外部逆变换、检查及写回','inverse_write_ms'),
        ('色调映射及拷贝','tonemap_copy_ms'),('桥接、同步及其他','bridge_other_ms'),('真实整帧','frame_ms'),('整帧 P95','frame_p95_ms')]]
    rows.append(('准备＋前向／RT＋后处理',[sum(full[m][k] for k in ['prepare_ms','forward_or_rt_api_ms','inverse_write_ms']) for m in models]))
    functions=[]
    for label,keys,missing in [('本眼编码及池化',['encode_ms'],'—'),('投射前 importance',['importance_ms'],'—'),
        ('Center splat',['splat_ms'],'—'),('中央左右眼融合',['fusion_ms'],'—'),('中央／单目深层主干',['center_trunk_ms'],'—'),
        ('Gather 返回本眼',['gather_ms'],'—'),
        ('本眼 H/16→H/8 上采样及解码',['native_h8_ms'],'计入中央主干'),('本眼 H/8→H/4 上采样及解码',['native_h4_ms'],'计入中央主干'),
        ('本眼 H/4→H/2 上采样、跳连及解码',['join_h2_ms','decode_h2_ms'],'计入中央主干'),
        ('本眼全分辨率解码及输出卷积',['decode_h1_ms'],'—')]:
        functions.append((label,[sum(functional[m][k] for k in keys) if all(functional[m].get(k) is not None for k in keys) else missing for m in models]))
    functions.append(('输出布局整理',[functional[m]['output_layout_ms'] if functional[m].get('output_layout_ms') else
                                     ('计入输出变换' if m=='rt-balanced' else '计入尾部') for m in models]))
    text='当前性能范围：H1、H2、H4、H8、H16、RT Balanced。\n'
    text+='仅 kitchen 单场景，1680×1760/眼，reuse on；单位 ms／双目帧。\n'
    text+='报告汇总各自已通过质量校验的最新适用测量；报告脚本本身不启动 GPU 测试。\n'
    text+='H1 为 native 优化版（kitchen 快速验证通过），H2 为已验收 native 路径；H4 系列为最新布局优化版，H8 为上一轮解码拼接优化版，H16 为本轮 NHWC 跳连、尾部卷积和 bias／RGB 布局融合优化版（kitchen 快速验证通过）。\n'
    text+='RT 执行含内部曝光及输入／输出变换，比较完整降噪流程看准备＋执行＋后处理。\n\n'
    text+='整帧分阶段耗时：\n'+table(rows)+'\n\n'
    text+='网络内部功能阶段耗时（独立 CUPTI 活动，不能相加替代非 profiling 前向延迟）：\n'+table(functions)+'\n\n'
    text+='中央主干：H1/H2 为 H/2→H/16→H/2；H4 为 H/4→H/16→H/4；H8 为 H/8→H/16→H/8；H16/RT 仅最深层瓶颈。\n'
    text+='H1 的 Gather 含中央特征 H/2→H 上采样，因此其全分辨率解码行不再含该上采样；其余模型的尾部行包含 H/2→H 上采样。\n'
    text+='SCF 输出布局整理已计入尾部；RT 已计入 API 内部输出变换。\n'
    for m in models:
        if functional[m]['unattributed_ms']:
            text+=f"{m} 另有未归属阶段的 8 字节 HtoD 拷贝 {functional[m]['unattributed_ms']:.6f} ms，保留在总 GPU 活动中。\n"
    out=ROOT/'outputs/active-scf-performance';out.mkdir(exist_ok=True)
    (out/'RESULTS.txt').write_text(text)
    (out/'results.json').write_text(json.dumps(dict(scene=scene,models=models,fullframe=[full[m] for m in models],
        functional=[functional[m] for m in models],provenance=audit,identity_verified=True,new_gpu_tests=0),indent=2)+'\n')
    print(text)

if __name__=='__main__':main()

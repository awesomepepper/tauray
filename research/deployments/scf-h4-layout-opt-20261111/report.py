"""Always show seven SCF models plus RT, with matched-scene provenance."""
import hashlib,json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'outputs/scf-h4-layout-opt-20261111'
MODELS=['scf-h4-on','scf-h4-local-direct-on','scf-h4-local-residual-on']
REUSED_MODELS=['scf-h8-on','scf-h8-local-direct-on','scf-h16-on','scf-h16-local-direct-on']
LABELS=['H4','H4 LS-D','H4 LS-R','H8','H8 LS-D','H16','H16 LS-D','RT Balanced']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(rows):
    lines=['| 阶段 | '+' | '.join(LABELS)+' |','|---|'+'---:|'*len(LABELS)]
    for label,values in rows:
        lines.append('| '+label+' | '+' | '.join(v if isinstance(v,str) else f'{v:.3f}' for v in values)+' |')
    return '\n'.join(lines)

def main():
    new=read(OUT/'kitchen/results.json')
    previous=ROOT/'outputs/scf-common-opt-20261111/optimized'
    old=read(ROOT/'outputs/seven-scenes-rtx4090/results.json')
    assert new['complete'] and new['completed_cases']==3 and new['scenes']==['kitchen']
    assert all(q['quality_guard_passed'] for q in new['quality'])
    assert all(r['unattributed_ms']==0 for r in new['functional'])
    manifest=read(OUT/'source-manifest.json')
    assert all(sha(ROOT/'repo'/p)==h for p,h in manifest.items())
    ablations=[];audits=[]
    for model in MODELS:
        name='kitchen-p00-'+model;a=OUT/'kitchen'/name;b=previous/name
        assert read(a/'input-hashes.json')==read(b/'input-hashes.json')
        assert read(a/'cameras.json')==read(b/'cameras.json')
        ca,cb=read(a/'command.json'),read(b/'command.json')
        normalize=lambda c:[v for v in c if not v.startswith(('--headless=','--timing-output='))]
        assert normalize(ca['command'])==normalize(cb['command'])
        assert all(ca[k]==cb[k] for k in ['gpu_uuid','renderer_sha256','protocol','reuse'])
        ma,mb=read(a/'metadata.json')['source'],read(b/'metadata.json')['source']
        assert ma['libraries']==mb['libraries']
        assert ma['h4_layout_optimization']['source_sha256']['inference_h4_layout_opt.py']==sha(ROOT/'repo/research/stereo_oidn/stereo_oidn/inference_h4_layout_opt.py')
        q=read(a/'quality.json')['h4_layout']
        assert len(q['exact_live_checks'])==3 and all(x['exact'] for x in q['exact_live_checks'])
        assert all(len(v)==20 for v in q['paired_forward_ms'].values())
        means=q['mean_ms'];saved=means['reference']-means['both']
        ablations.append(dict(model=model,mean_ms=means,saved_ms=saved,reduction_percent=100*saved/means['reference'],isolated_stages=q['isolated_stages']))
        audits.append(dict(model=model,input_camera_render_identity=True,native_libraries_unchanged=True,exact_live_checks=3))
    rt_dir=ROOT/'outputs/seven-scenes-rtx4090/kitchen-p00-rt-balanced'
    first=OUT/'kitchen/kitchen-p00-scf-h4-on'
    assert read(first/'input-hashes.json')==read(rt_dir/'input-hashes.json')
    assert read(first/'cameras.json')==read(rt_dir/'cameras.json')
    full={r['model']:r for r in new['fullframe']}
    func={r['model']:r for r in new['functional']}
    previous_results=read(previous/'results.json')
    assert previous_results['protocol']==new['protocol']==old['protocol']
    for model in REUSED_MODELS:
        source=previous/('kitchen-p00-'+model)
        assert read(first/'input-hashes.json')==read(source/'input-hashes.json')
        assert read(first/'cameras.json')==read(source/'cameras.json')
        command=read(source/'command.json')
        assert all(command[k]==ca[k] for k in ['gpu_uuid','renderer_sha256','protocol','reuse'])
        assert normalize(command['command'])==normalize(ca['command'])
        full[model]=next(r for r in previous_results['fullframe'] if r['scene']=='kitchen' and r['model']==model)
        func[model]=next(r for r in previous_results['functional'] if r['scene']=='kitchen' and r['model']==model)
    full['rt-balanced']=next(r for r in old['fullframe'] if r['scene']=='kitchen' and r['model']=='rt-balanced')
    rt=dict(next(r for r in old['functional'] if r['scene']=='kitchen' and r['model']=='rt-balanced'))
    rt.update(native_h8_ms=rt['decode_h8_ms'],native_h4_ms=rt['decode_h4_ms'],join_h2_ms=0)
    func['rt-balanced']=rt
    models=MODELS+REUSED_MODELS+['rt-balanced']
    rows=[(label,[full[m][k] for m in models]) for label,k in [('渲染','render_ms'),('API 外部在线准备','prepare_ms'),
        ('网络前向／RT 执行','forward_or_rt_api_ms'),('外部逆变换、检查及写回','inverse_write_ms'),
        ('色调映射及拷贝','tonemap_copy_ms'),('桥接、同步及其他','bridge_other_ms'),('真实整帧','frame_ms'),('整帧 P95','frame_p95_ms')]]
    rows.append(('准备＋前向／RT＋后处理',[sum(full[m][k] for k in ['prepare_ms','forward_or_rt_api_ms','inverse_write_ms']) for m in models]))
    functions=[]
    for label,keys,missing in [('本眼编码及池化',['encode_ms'],'—'),('投射前 importance',['importance_ms'],'—'),
        ('Center splat',['splat_ms'],'—'),('中央左右眼融合',['fusion_ms'],'—'),('中央／单目深层主干',['center_trunk_ms'],'—'),
        ('Gather 返回本眼',['gather_ms'],'—'),('LocalSkip 本眼融合',['local_fusion_ms'],'—'),
        ('本眼 H/16→H/8 上采样及解码',['native_h8_ms'],'计入中央主干'),('本眼 H/8→H/4 上采样及解码',['native_h4_ms'],'计入中央主干'),
        ('本眼 H/4→H/2 上采样、跳连及解码',['join_h2_ms','decode_h2_ms'],'—'),('本眼 H/2→全分辨率及输出卷积',['decode_h1_ms'],'—')]:
        functions.append((label,[sum(func[m][k] for k in keys) if all(func[m].get(k) is not None for k in keys) else missing for m in models]))
    result=dict(complete=True,scope='three H4 variants, kitchen only; not seven-scene final acceptance',ablations=ablations,audits=audits,
        quality=[dict(model=q['model'],passed=q['quality_guard_passed'],delta=q['delta']) for q in new['quality']],
        source_hashes=manifest,rt_reference='previous matched kitchen RT Balanced baseline, not rerun',
        reused_scf_reference=dict(models=REUSED_MODELS,source=str(previous),scene='kitchen',rerun=False),
        fullframe=list(full.values()),functional=list(func.values()))
    (OUT/'comparison-all-models.json').write_text(json.dumps(result,indent=2)+'\n')
    text='H4 布局优化：仅 kitchen 三个模型的小范围验证\n单位：ms／双目帧；每眼 1680×1760，reuse on。\n'
    text+='RT Balanced 引自此前同卡、同 kitchen、同协议基线，本次未重跑。\n'
    text+='H4 三个变体采用最新布局优化结果；H8/H8 LS-D/H16/H16 LS-D 引用上一轮优化后的 kitchen 结果，本次未重跑。\n'
    text+='两张表固定包含七个 SCF 模型和 RT Balanced；所有列均为 kitchen 单场景，不混用七场景平均。\n'
    text+='RT 执行含内部曝光及输入／输出变换；比较完整降噪过程应看最后一行。\n\n'
    text+='同输入交替 A/B（reference 为已启用上一轮本眼解码拼接优化的版本）：\n'
    for r in ablations:text+=r['model']+': '+json.dumps(r['mean_ms'])+f"; 减少 {r['saved_ms']:.3f} ms，{r['reduction_percent']:.2f}%\n"
    text+='\n整帧分阶段耗时：\n'+table(rows)
    text+='\n\n网络内部功能阶段耗时（独立 CUPTI GPU 活动；不能相加替代非 profiling 延迟）：\n'+table(functions)+'\n'
    text+='\n原始质量门槛 3/3 通过；真实输入新拼接/gather 9 次逐位一致；12 个 trace 无未归属活动。\n'
    text+='这只是单场景候选验证，完整七模型七场景测试留待所有优化完成。\n'
    (OUT/'RESULTS.txt').write_text(text);print(text)

if __name__=='__main__':main()

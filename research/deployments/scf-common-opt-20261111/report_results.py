"""Audit the complete matrix and print matched latency and functional tables."""
import hashlib
import json
import statistics as stats
from pathlib import Path

ROOT=Path(__file__).resolve().parents[4]
OUT=ROOT/'outputs/scf-common-opt-20261111'
MODELS=['scf-h4-on','scf-h4-local-direct-on','scf-h4-local-residual-on','scf-h8-on',
        'scf-h8-local-direct-on','scf-h16-on','scf-h16-local-direct-on']
LABELS=['H4','H4 LS-D','H4 LS-R','H8','H8 LS-D','H16','H16 LS-D']
TABLE_MODELS=MODELS+['rt-balanced']
TABLE_LABELS=LABELS+['RT Balanced']
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(labels,rows,digits=3):
    lines=['| 阶段 | '+' | '.join(labels)+' |','|---|'+'---:|'*len(labels)]
    for label,values in rows:
        lines.append('| '+label+' | '+' | '.join(v if isinstance(v,str) else f'{v:.{digits}f}' for v in values)+' |')
    return '\n'.join(lines)

def main():
    new=read(OUT/'optimized/results.json')
    old=read(ROOT/'outputs/seven-scenes-rtx4090/results.json')
    assert new['protocol']==old['protocol'] and new['scenes']==old['scenes']
    assert new['hardware']==old['hardware']
    assert new['complete'] and new['completed_cases']==49
    assert all(q['quality_guard_passed'] for q in new['quality'])
    assert all(r['unattributed_ms']==0 for r in new['functional'])
    paired={model:[] for model in MODELS}
    audits=[]
    source=ROOT/'repo/research/stereo_oidn/stereo_oidn/inference_join_opt.py'
    for case in read(OUT/'optimized/matrix.json')['cases']:
        name=f"{case['scene']}-p00-{case['model']}"
        a=OUT/'optimized'/name;b=ROOT/'outputs/seven-scenes-rtx4090'/name
        ca,cb=read(a/'command.json'),read(b/'command.json')
        normalize=lambda c:[v for v in c if not v.startswith(('--headless=','--timing-output='))]
        assert normalize(ca['command'])==normalize(cb['command'])
        assert all(ca[k]==cb[k] for k in ('protocol','gpu_uuid','renderer_sha256','reuse'))
        assert read(a/'input-hashes.json')==read(b/'input-hashes.json')
        assert read(a/'cameras.json')==read(b/'cameras.json')
        assert read(a/'output-check.json')['writeback_exact']
        meta=read(a/'metadata.json')['source']
        assert meta['common_optimization']['enabled']
        assert meta['common_optimization']['module_sha256']==sha(source)
        assert meta['libraries']==read(b/'metadata.json')['source']['libraries']
        q=read(a/'quality.json')['decoder_joins']
        assert q['exact_live_checks'] and all(r['exact'] for r in q['exact_live_checks'])
        assert all(len(v)==20 for v in q['paired_forward_ms'].values())
        row=dict(**case,**q['mean_ms'])
        row['saved_ms']=row['baseline']-row['optimized']
        paired[case['model']].append(row)
        audits.append(dict(**case,inputs_and_cameras_exact=True,render_protocol_exact=True,
                           native_libraries_unchanged=True,join_checks=len(q['exact_live_checks'])))
    summary=[]
    for model in MODELS:
        rows=paired[model];assert len(rows)==7
        entry=dict(model=model,**{k:stats.mean(r[k] for r in rows) for k in ('baseline','optimized','saved_ms')})
        entry['reduction_percent']=entry['saved_ms']/entry['baseline']*100
        entry['improved_scenes']=sum(r['saved_ms']>0 for r in rows)
        summary.append(entry)
    full={r['model']:r for r in new['fullframe_average']}
    functional={r['model']:r for r in new['functional_average']}
    original={r['model']:r for r in old['fullframe_average']}
    # Always retain the official backend reference, with its measurement origin
    # stated explicitly. SCF candidate iteration does not require rerunning RT.
    full['rt-balanced']=original['rt-balanced']
    rt=dict(next(r for r in old['functional_average'] if r['model']=='rt-balanced'))
    rt.update(native_h8_ms=rt['decode_h8_ms'],native_h4_ms=rt['decode_h4_ms'],join_h2_ms=0)
    functional['rt-balanced']=rt
    rows=[]
    for label,key in [('渲染','render_ms'),('API 外部在线准备','prepare_ms'),('网络前向／RT 执行','forward_or_rt_api_ms'),
                      ('外部逆变换、检查及写回','inverse_write_ms'),('色调映射及拷贝','tonemap_copy_ms'),
                      ('桥接、同步及其他','bridge_other_ms'),('真实整帧','frame_ms'),('各场景整帧 P95 的平均','frame_p95_scene_mean_ms')]:
        rows.append((label,[full[m][key] for m in TABLE_MODELS]))
    denoise=lambda r:sum(r[k] for k in ('prepare_ms','forward_or_rt_api_ms','inverse_write_ms'))
    rows.append(('准备＋前向／RT＋后处理',[denoise(full[m]) for m in TABLE_MODELS]))
    functions=[]
    for label,keys,missing in [('本眼编码及池化',['encode_ms'],'没有此阶段'),('投射前 importance',['importance_ms'],'没有此阶段'),
          ('Center splat',['splat_ms'],'没有此阶段'),('中央左右眼融合',['fusion_ms'],'没有此阶段'),
          ('中央／单目深层主干',['center_trunk_ms'],'没有此阶段'),('Gather 返回本眼',['gather_ms'],'没有此阶段'),
          ('LocalSkip 本眼融合',['local_fusion_ms'],'没有此阶段'),
          ('本眼 H/16→H/8 上采样及解码',['native_h8_ms'],'已计入中央主干'),
          ('本眼 H/8→H/4 上采样及解码',['native_h4_ms'],'已计入中央主干'),
          ('本眼 H/4→H/2 上采样、跳连及解码',['join_h2_ms','decode_h2_ms'],'没有此阶段'),
          ('本眼 H/2→全分辨率及输出卷积',['decode_h1_ms'],'没有此阶段')]:
        functions.append((label,[sum(functional[m][k] for k in keys) if all(functional[m].get(k) is not None for k in keys) else missing for m in TABLE_MODELS]))
    quality=dict(cases=49,all_passed=True,
                 worst_hdr_relative=max(d['hdr_relative'] for q in new['quality'] for d in q['delta']),
                 worst_psnr_delta=min(d['psnr_delta'] for q in new['quality'] for d in q['delta']),
                 worst_ssim_delta=min(d['ssim_delta'] for q in new['quality'] for d in q['delta']))
    result=dict(complete=True,paired_forward=summary,paired_per_scene=[r for m in MODELS for r in paired[m]],
                audits=audits,quality=quality,
                historical_comparison=[dict(model=m,previous_frame_ms=original[m]['frame_ms'],frame_ms=full[m]['frame_ms'],
                    previous_denoise_ms=denoise(original[m]),denoise_ms=denoise(full[m])) for m in MODELS])
    (OUT/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    text='七个 SCF 模型共有阶段优化：七场景复测\n单位：ms／双目帧；每眼 1680×1760，reuse on。\n\n'
    text+='同输入、同权重、同卷积 tile，交替 A/B 的网络前向；各场景均值等权汇总：\n'
    text+=table(LABELS,[(label,[r[key] for r in summary]) for label,key in [('原实现','baseline'),('优化后','optimized'),('减少','saved_ms'),('下降百分比（%）','reduction_percent')]])
    text+='\n\nRT Balanced 引自此前同一 RTX 4090、同七场景及同协议完整基线，本次未重测。\n'
    text+='RT 执行含内部曝光及输入／输出变换，比较完整降噪过程应看准备＋执行＋后处理。\n'
    text+='\n整帧分阶段耗时（SCF 本次独立在线复测，80 个非 profiling 帧／场景）：\n'+table(TABLE_LABELS,rows)
    text+='\n\n网络内部功能阶段耗时（独立 CUPTI GPU 活动耗时；不能相加替代非 profiling 前向延迟）：\n'+table(TABLE_LABELS,functions)
    text+='\n\n中央主干范围：H4 为 H/4→H/16→H/4，H8 为 H/8→H/16→H/8，H16 仅最深层瓶颈。\n'
    text+='质量、输入身份、原渲染协议及 native 库审计：49/49 通过；GPU 活动均已归属。\n'
    text+='历史整帧结果仅作参考；优化归因以同一进程内同输入交替 A/B 为准。\n'
    (OUT/'优化后性能测试结果.txt').write_text(text)
    print(text)

if __name__=='__main__':main()

#!/usr/bin/env python3
"""Summarize completed H1 evidence, including limits and rejected layout trial."""
import json
import subprocess
from pathlib import Path
from migrate_rtx4090_h1 import ROOT, REPO, SOURCE, SNAP, DEP, CP, CP_SHA, read, write, sha


def main():
    out=ROOT/'outputs/h1-acceptance'
    live=out/'kitchen-live'
    case=live/'kitchen-p00-scf-h1-on'
    migration=read(DEP/'migration.json')
    load=read(out/'original-pytorch/load.json')
    quality=read(out/'original-pytorch/quality.json')
    smoke=read(out/'training-smoke/training-smoke.json')
    state=read(out/'relocated-state/relocated-state.json')
    assert read(DEP/'single-gpu-config.json')==read(out/'relocated-state/single-gpu-config.json')
    performance=read(live/'results.json')
    live_quality=read(case/'quality.json')
    assert all(r['complete'] for r in (load,quality,smoke,state,performance))
    assert live_quality['quality_guard_passed'] and performance['completed_cases']==1
    assert sha(SOURCE/CP)==CP_SHA
    assert sha(SOURCE/'on/results/scf-h1-on/latest.training.pth')==load['full_state_sha256']
    assert not read(case/'metadata.json')['source']['channels_last']
    assert len((case/'worker.jsonl').read_text().splitlines())==116
    assert len(list(case.glob('trace-1[1][2-5].json')))==4
    assert '3 passed' in (ROOT/'logs/h1-adapter-tests.log').read_text()
    matrix=read(live/'matrix.json')
    assert all(sha(path)==digest for path,digest in matrix['source_files'].items())
    baseline=ROOT/'outputs/kitchen-rtx4090/kitchen-p00-scf-h2-on'
    assert read(case/'input-hashes.json')==read(baseline/'input-hashes.json')
    assert read(case/'cameras.json')==read(baseline/'cameras.json')
    v=migration['verification']
    assert (v['approved_entries'],v['samples'],v['unique_geometry'],v['geometry_files'])==(681,272,124,496)
    trial=read(out/'channels-last-trial/kitchen-p00-scf-h1-on/forward-comparison.json')
    receipts={p.name:read(p) for p in (ROOT/'build/sm89-h1').glob('*.so.json')}
    assert len(receipts)==2 and all(r['cuda_arch']=='89' for r in receipts.values())
    for name,record in receipts.items():
        assert sha(ROOT/'build/sm89-h1'/name.removesuffix('.json'))==record['library_sha256']
    code=[REPO/'tools'/name for name in ('migrate_rtx4090_h1.py','accept_rtx4090_h1.py','benchmark_rtx4090_h1.py',
         'rtx4090_h1_live.py','write_rtx4090_h1_acceptance.py','build_scf_geometry.py','report_rtx4090_performance.py')]
    code += [REPO/'research/stereo_oidn/stereo_oidn'/name for name in ('inference_h1.py','inference_geometry.py')]
    code.append(DEP/'single-gpu-config.json')
    frozen=read(SNAP/'inventory.json')
    assert all(sha(SNAP/'sources'/r['path'])==r['sha256'] for r in frozen['sources'])
    missing_prepare=REPO/'research/deployments/rtx4090/data2/syq/stereo-oidn-scf-wide-20261018/prepare.py'
    result=dict(complete=True,model='SCF H1→H1',reuse='on',epoch=2000,
        paths=dict(original=str(SOURCE),snapshot=str(SNAP),deployment=str(DEP),outputs=str(out),live=str(live)),
        git_parent=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip(),
        branch=subprocess.check_output(['git','-C',str(REPO),'branch','--show-current'],text=True).strip(),
        code_sha256={str(p.relative_to(REPO)):sha(p) for p in code},
        source_audit=read(live/'source-audit.json'),
        geometry=dict(samples=v['samples'],unique=v['unique_geometry'],files=v['geometry_files'],
             all_original_hashes_verified=True,scale=1,cache_rebuilt=False,
             unavailable_capture_provenance=v['unavailable_capture_provenance'],
             legacy_wide_prepare_available=missing_prepare.is_file()),
        strict_load=load,original_pytorch_quality=quality,training_smoke=smoke,relocated_state=state,
        build_receipts=receipts,adapter_tests=dict(passed=3,log=str(ROOT/'logs/h1-adapter-tests.log')),
        live_quality=live_quality,performance=performance,
        forward_comparison=read(case/'forward-comparison.json'),prepare_comparison=read(case/'prepare-comparison.json'),
        input_hashes_match_prior_kitchen_reuse_on=True,prior_input_reference=str(baseline),
        layout_trial=dict(path=str(out/'channels-last-trial'),quality_guard_passed=True,comparison=trial,
            promoted=False,reason='No measured forward speed benefit; original NCHW remains default'),
        excluded_attempts=[dict(path=str(out/'failed-layout-attempt'),reason='Initial noncontiguous output rejected by native inverse; fixed and rerun')],
        limits=['Only two offline quality pairs and kitchen p00 live acceptance; no full evaluation.',
                'No long training, old workflow, queue, cron, or geometry rebuild was started.',
                'Original epoch-2000 OneCycle is exhausted. Single-GPU state copy is not bitwise continuation.',
                'Historical wide prepare.py and 16 RAW capture manifests are absent; full geometry reconstruction is not validated.',
                'GPU0 only; unrelated GPU1 workload was left running.'])
    write(REPO/'research/deployments/rtx4090-h1-acceptance.json',result)
    f=performance['fullframe'][0]
    prep=result['prepare_comparison']['mean_ms']
    lines=[
        'SCF H1→H1 / reuse-on / epoch 2000 / RTX 4090：补充迁移验收通过', '',
        f'原始补传目录：{SOURCE}',f'不可改写代码快照：{SNAP}',f'当前部署：{DEP}',
        f'最终权重：{SOURCE/CP}',f'SHA256：{CP_SHA}',
        f'原始完整状态：{SOURCE}/on/results/scf-h1-on/latest.training.pth',
        f'独立重定位状态：{state["path"]}',
        f'单 GPU 配置：{out}/relocated-state/single-gpu-config.json','',
        '校验：681 条原审计记录；272 个样本引用；124 组 H1 缓存；496 个数组哈希全部通过。',
        '权重严格加载；完整状态与最终模型一致；Adam、scheduler、AMP 精确恢复。',
        '冻结配置与实际配置仅 execution/gpu_uuid 元数据不同；实际配置与最终 attempt 一致。',
        '原 PyTorch：oldnoise 与 kitchen 各一对，和源服务器质量比较均通过原误差门槛。',
        f'训练 smoke：8 次单对样本累积、1 次 Adam 更新，保存恢复通过；峰值显存 {smoke["peak_memory_bytes"]/2**30:.2f} GiB。',
        '未覆盖原权重或完整训练状态。单 GPU 副本中所有张量保持原值，调度仍处于 epoch 2000 完成状态。',
        '3 项适配器检查通过；两份独立 SM89 几何库有源码、构建参数及二进制 SHA 收据。','',
        '实时验收：1680×1760/眼，kitchen p00，双目 reuse-on，保留 temporal reuse。',
        '16 warmup + 80 无 profiler 整帧 + 16 CUDA Event 阶段 + 4 CUPTI 帧，全部完成。',
        '当前在线 H1 几何同时对照原 PyTorch 和已验证 H1 缓存，图像质量门槛通过。',
        '原始 AOV 和相机与此前 kitchen reuse-on 测试逐位一致；缓存仅作质量参照。',
        f'整帧均值 {f["frame_ms"]:.3f} ms，P95 {f["frame_p95_ms"]:.3f} ms。',
        f'分阶段均值：渲染 {f["render_ms"]:.3f}；在线准备 {f["prepare_ms"]:.3f}；网络 {f["forward_or_rt_api_ms"]:.3f}；',
        f'逆变换/回写 {f["inverse_write_ms"]:.3f}；tonemap/copy {f["tonemap_copy_ms"]:.3f}；桥接及其他 {f["bridge_other_ms"]:.3f} ms。',
        f'独立在线准备比较：原 PyTorch {prep["pytorch"]:.3f} ms，native H1 {prep["native_h1"]:.3f} ms。',
        '网络保持原始 NCHW；channels-last 候选质量通过但未显示前向收益，未设为默认。',
        '内部阶段以 CUPTI GPU busy 独立报告；双眼 gather/decode 相加，输出布局转换明确计时。',
        f'整帧 CSV：{live}/fullframe.csv',f'功能阶段 CSV：{live}/functional-stages.csv',
        f'CUDA Event CSV：{live}/event-stages.csv',f'完整报告：{live}/results.json','',
        f'运行命令与部署说明：{DEP}/README.txt',
        '未启动长训练或全量测试；未运行旧 workflow/prepare/train 控制器，未安装定时任务。',
        '未验证多 GPU 续训；GPU1 上其他任务未中断。',
        '几何重建仍缺旧 wide prepare.py 和 16 个历史 RAW capture manifest；全部缺项记录在 JSON。',
        '该限制不影响已校验 H1 缓存的训练/评测，也不影响当前实际 AOV 的在线几何。',
    ]
    (REPO/'research/deployments/rtx4090-h1-acceptance.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(complete=True,frame_ms=f['frame_ms'],network_ms=f['forward_or_rt_api_ms']),indent=2))


if __name__=='__main__':
    main()

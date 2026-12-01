#!/usr/bin/env python3
"""Write a readable final report only after all 147 cases are validated."""
import argparse,csv,hashlib,json
from pathlib import Path
SCENES=['kitchen','bathroom','living-room-2','modern-hall','staircase','bathroom2','living-room']
ORDER=['scf-h2-on','scf-h2-off','scf-h4-on','scf-h4-off','scf-h4-local-direct-on','scf-h4-local-direct-off','scf-h4-local-residual-on','scf-h4-local-residual-off','scf-h8-on','scf-h8-off','scf-h8-local-direct-on','scf-h16-on','scf-h16-local-direct-on','mono-ft-on','mono-ft-off','high-ft-on','high-ft-off','official-weights','rt-fast','rt-balanced','rt-high']
FRAME=[('render_ms','渲染'),('prepare_ms','输入准备'),('forward_or_rt_api_ms','网络或RT API'),('inverse_write_ms','逆变换及写回'),('tonemap_copy_ms','色调映射及复制'),('bridge_other_ms','桥接及其他'),('frame_ms','整帧'),('frame_p95_ms','整帧P95')]
NETWORK=[('input_layout_ms','布局转换'),('encode_ms','编码'),('importance_ms','重要性'),('splat_ms','Splat'),('fusion_ms','中心融合'),('center_trunk_ms','中心主干'),('gather_ms','Gather'),('local_fusion_ms','LocalSkip'),('decode_h8_ms','H8解码'),('decode_h4_ms','H4解码'),('join_h2_ms','H2拼接'),('decode_h2_ms','H2解码'),('decode_h1_ms','H1解码')]
def read(p):return json.loads(p.read_text())
def csvout(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def human(rows,columns):
 header=['模型']+[v for _,v in columns]
 return [' | '.join(header)]+[' | '.join([r['model']]+['—' if r.get(k) is None else f'{r[k]:.3f}' for k,_ in columns]) for r in rows]
def main():
 p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();out=a.output
 data=read(out/'results.json');manifest=read(out/'matrix.json')
 assert data['complete'] and data['completed_cases']==147 and not data['failed']
 assert set(data['scenes'])==set(SCENES) and set(data['models'])==set(ORDER)
 expected={(s,m) for s in SCENES for m in ORDER}
 assert {(r['scene'],r['model']) for r in data['fullframe']}==expected
 assert {(r['scene'],r['model']) for r in data['quality']}==expected
 assert all(v is True for r in data['input_bitwise_equal'].values() for v in r.values())
 for r in data['quality']:
  if r['model'].startswith('rt-'):assert r['finite']
  else:assert r['quality_guard_passed']
 frame={r['model']:r for r in data['fullframe_average']};network={r['model']:dict(r) for r in data['functional_average']}
 for m,r in network.items():
  for k in ('h8','h4'):
   if r.get('decode_'+k+'_ms') is None:r['decode_'+k+'_ms']=r.get('native_'+k+'_ms')
  r['network_gpu_busy_ms']=sum(r.get(k) or 0 for k,_ in NETWORK)
  assert r['unattributed_ms']<0.01,(m,r['unattributed_ms'])
 rows=[frame[m] for m in ORDER];netrows=[network[m] for m in ORDER]
 csvout(out/'整帧分阶段耗时-七场景平均.csv',[{'模型':r['model'],**{label:r[k] for k,label in FRAME}} for r in rows])
 csvout(out/'网络内部功能阶段耗时-七场景平均.csv',[{'模型':r['model'],**{label:r.get(k) for k,label in NETWORK},'网络GPU活动合计':r['network_gpu_busy_ms']} for r in netrows])
 text=['RTX 4090 七场景性能测试结果','',
 '范围：7 场景 × 21 组模型/配置 = 147 组。全部完成并通过对应质量及写回检查。',
 '场景：'+', '.join(SCENES),
 '设备：GPU0 / '+manifest['gpu_uuid'],
 '口径：每眼 1680×1760，双目；各场景 p00，相同源服务器渲染参数、相机及 seed=330001。',
 '每组 16 帧预热、80 帧无 profiler 整帧计时、16 帧独立 CUDA Event、4 帧独立 CUPTI。',
 '下表单位：ms / 双目帧。平均值对七场景等权平均。P95 为每模型七场景共 560 帧的合并分位数。',
 'fullframe-average.csv 另保留 frame_p95_scene_mean_ms，供对照源服务器的各场景 P95 再平均口径。',
 'reuse-on/off 仅指跨眼 stereo reuse；temporal reuse 始终开启。每场景、同 reuse 配置下输入及相机逐位一致。',
 '', '整帧分阶段耗时（七场景平均）','']+human(rows,FRAME)+['',
 '网络内部功能阶段（独立 CUPTI 帧的 GPU 活动耗时，七场景平均）','']+human(netrows,NETWORK+[('network_gpu_busy_ms','网络活动合计')])+['',
 '说明：',
 '1. RT API 整体调用包含内部曝光及输入/输出变换；网络内部表仅列编码、主干和解码核活动。',
 '2. CUPTI、Event 和无 profiler 整帧来自不同采样帧；不要用内部活动合计替代整帧网络耗时。',
 '3. 各架构保留原有功能边界：H2 主干包括 H2→H16→H2，H4/H8 同理；缺失阶段用 — 表示。',
 '4. H4 的已有 h4:: 标签已正确归类；Mono 已补采功能标签；High 的输入布局复制单独列出。',
 '5. 未修改模型权重、精度或质量阈值；采样范围仍为七场景各 p00，不等于所有视角的质量评测。',
 '', '详细文件：',
 'fullframe.csv：147 组逐场景整帧阶段均值及 P95。',
 'functional-stages.csv：147 组逐场景功能阶段 CUPTI 均值，含前后处理。',
 'gpu-busy-stages.csv：每组各功能阶段的 CUPTI 均值、P95（4 样本）。',
 'event-stages.csv：每组独立 CUDA Event 阶段均值及 P95（16 样本）。',
 'results.json：完整汇总、质量结果和输入一致性审计。',
 '每个场景/模型目录：116 帧记录、渲染参数、4 份 CUPTI trace 及其逐核归类。',
 'superseded-profiles / failed-attempts：被替换的历史记录，均不计入最终结果。']
 (out/'性能测试结果.txt').write_text('\n'.join(text)+'\n')
 receipts={}
 for name in ['results.json','matrix.json','fullframe.csv','functional-stages.csv','fullframe-average.csv','functional-stages-average.csv','event-stages.csv','gpu-busy-stages.csv','性能测试结果.txt']:
  receipts[name]=hashlib.sha256((out/name).read_bytes()).hexdigest()
 (out/'report-verification.json').write_text(json.dumps(dict(complete=True,cases=147,headline_frames=147*80,event_frames=147*16,cupti_frames=147*4,quality_checks=147,all_scene_reuse_inputs_equal=True,report_sha256=receipts),indent=2)+'\n')
 print(out/'性能测试结果.txt')
if __name__=='__main__':main()

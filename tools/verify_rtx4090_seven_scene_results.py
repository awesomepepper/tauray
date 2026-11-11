#!/usr/bin/env python3
"""Verify the completed seven-scene matrix and record migration acceptance."""
import importlib.util,json,hashlib,collections,subprocess,datetime
from pathlib import Path
root=Path(__file__).resolve().parents[2];repo=root/'repo';out=root/'outputs/seven-scenes-rtx4090'
r=json.loads((out/'results.json').read_text());status=json.loads((out/'status.json').read_text());matrix=json.loads((out/'matrix.json').read_text())
assert r['complete'] and status['complete'] and status['finished']
assert len(status['cases'])==147 and all(c['passed'] for c in status['cases'])
spec=importlib.util.spec_from_file_location('bench',repo/'tools/benchmark_rtx4090_live.py');bench=importlib.util.module_from_spec(spec);spec.loader.exec_module(bench)
checks=[]
for case in matrix['cases']:
 scene,model=case['scene'],case['model'];p=out/f'{scene}-p00-{model}'
 cmd=json.loads((p/'command.json').read_text());expected,source,reuse=bench.command_for(scene,model,p)
 assert bench.normalized(cmd['command'])==bench.normalized(expected),(scene,model)
 assert cmd['renderer_sha256']==matrix['renderer_sha256'] and cmd['gpu_uuid']==matrix['gpu_uuid']
 assert cmd['protocol']==matrix['protocol'] and cmd['reuse']==reuse
 for name in ['worker.jsonl','frame-timing.jsonl']:
  rows=[json.loads(x) for x in (p/name).read_text().splitlines()]
  assert [x['frame'] for x in rows]==list(range(116)),(scene,model,name)
 q=json.loads((p/'output-check.json').read_text());assert q['finite'] and q['writeback_exact']
 traces=[p/f'trace-{i}.json' for i in range(112,116)]
 assert all(f.is_file() and f.with_name(f.stem+'-attribution.json').is_file() for f in traces)
 checks.append(dict(scene=scene,model=model,command_matches_source=True,all_116_frame_ids_exact=True,finite_and_writeback=True,cupti_traces=4,reused=(p/'reused-from.json').exists()))
assert all(hashlib.sha256(Path(f).read_bytes()).hexdigest()==h for f,h in matrix['source_files'].items())
assert max(x['unattributed_ms'] for x in r['functional'])==0
assert not subprocess.check_output(['git','diff','56892c1d688729f6e9f63b8b08063861c022d38f','--','research/migrations/selected_training_live_20261111'],cwd=repo)
for row in r['fullframe_average']:
 assert row['scenes']==7 and row['frames']==560
 assert abs(row['frame_ms']-sum(row[k] for k in ['render_ms','prepare_ms','forward_or_rt_api_ms','inverse_write_ms','tonemap_copy_ms','bridge_other_ms']))<1e-8
record=dict(complete=True,created_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),tested_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),output=str(out),source_snapshot_unchanged=True,verification=json.loads((out/'report-verification.json').read_text()),scenes=r['scenes'],models=r['models'],input_bitwise_equal=r['input_bitwise_equal'],unattributed_gpu_busy_ms=0,fullframe_average=r['fullframe_average'],functional_average=r['functional_average'],cases=checks)
(out/'acceptance.json').write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
(repo/'research/deployments/rtx4090-seven-scene-acceptance.json').write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
text=(out/'性能测试结果.txt').read_text()+'\n证据目录：'+str(out)+'\n测试代码提交：'+record['tested_commit']+'\n原始迁移快照保持不变。\n'
(repo/'research/deployments/rtx4090-seven-scene-acceptance.txt').write_text(text)
print('PASS 147/147 cases, source commands, 17052 frame records per stream, 588 CUPTI traces, zero unattributed GPU activity, immutable source snapshot')
print('Reused cases:',sum(c['reused'] for c in checks),'fresh cases:',sum(not c['reused'] for c in checks))

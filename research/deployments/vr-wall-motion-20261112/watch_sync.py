import json,time
from pathlib import Path
src=Path('/home/syq/.codex/sessions/2026/11/11/rollout-2026-11-11T11-59-51-01a1ca7a-8d52-7712-abcc-4cc5f51764e1.jsonl')
out=Path('/ssd7/syq/stereo-oidn-migration/outputs/vr-wall-motion-20261112/sync-watch.json')
while True:
 messages=[]
 for line in src.read_text().splitlines():
  try:x=json.loads(line)
  except json.JSONDecodeError:continue
  p=x.get('payload',{})
  if x.get('type')=='response_item' and p.get('type')=='message' and p.get('role')=='assistant' and p.get('phase') in ['commentary','final']:
   messages.append(dict(timestamp=x['timestamp'],phase=p['phase'],text='\n'.join(c.get('text','') for c in p.get('content',[]) if c.get('type')=='output_text')))
 tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(dict(polled_at=time.time(),state='monitoring; completion requires review, not inferred from inactivity',latest=messages[-3:]),ensure_ascii=False,indent=2));tmp.replace(out)
 time.sleep(15)

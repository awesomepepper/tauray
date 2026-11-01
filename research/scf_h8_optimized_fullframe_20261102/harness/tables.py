"""Symmetric functional groups: measured GPU activities, not wall latency."""
import csv,json,statistics
from pathlib import Path
P=Path(__file__).resolve().parent
def rt(*names):return ['rt::'+n for n in names]
GROUPS=[
 ('Camera/midpoint GPU work',['stage::prepare.camera'],[]),
 ('Surface visibility',['stage::prepare.visibility'],[]),
 ('H8 central mapping',['stage::prepare.geometry'],[]),
 ('Input sanitization',['stage::prepare.clean'],['stage::external.clean']),
 ('RT input buffer copy',[],['stage::external.input_copy']),
 ('Exposure',['stage::prepare.exposure'],rt('autoexposure.downsample','autoexposure.reduce','autoexposure.final')),
 ('Input transform and pack',['stage::prepare.pu_pack'],rt('input.process')),
 ('Eye encoder H to H8',['h8::encode'],rt('enc_conv0','enc_conv1','pool1','enc_conv2','pool2','enc_conv3','pool3')),
 ('Importance',['h8::importance'],[]),
 ('Center splat',['h8::splat'],[]),
 ('Center fusion',['h8::fusion'],[]),
 ('Trunk H8 to H16 to H8',['h8::center_trunk'],rt('enc_conv4','pool4','enc_conv5a','enc_conv5b','dec4.upsample','dec_conv4a.main','dec_conv4a.skip_add','dec_conv4b')),
 ('Return gather',['h8::gather'],[]),
 ('Eye decoder H8 to H4',['h8::native_h4'],rt('dec3.upsample','dec_conv3a.main','dec_conv3a.skip_add','dec_conv3b')),
 ('Eye decoder H4 to H2',['h8::join_h2','h8::decode_h2'],rt('dec2.upsample','dec_conv2a.main','dec_conv2a.skip_add','dec_conv2b')),
 ('Eye decoder H2 to H',['h8::decode_h1'],rt('dec1.upsample','dec_conv1a.main','dec_conv1a.skip_add','dec_conv1b','dec_conv0')),
 ('Output inverse transform',['stage::post.inverse'],rt('output.process')),
 ('Finite check',['stage::post.finite_check'],['stage::post.finite_check']),
 ('Output writeback',['stage::post.writeback'],['stage::post.writeback']),
 ('Unattributed GPU activity',['unattributed'],['unattributed']),
]
def main():
 r=json.loads((P/'results.json').read_text());assert r['complete']
 rows=[]
 for scene in dict.fromkeys(x['scene'] for x in r['fullframe']):
  for method,col in [('scf-h8-wide',1),('rt-balanced',2)]:
   values={x['stage']:x['ms'] for x in r['busy_stages'] if x['scene']==scene and x['method']==method}
   assigned=[k for g in GROUPS for k in g[col]]
   assert len(assigned)==len(set(assigned));assert not set(values)-set(assigned),(method,set(values)-set(assigned))
   for g in GROUPS:
    rows.append(dict(scene=scene,method=method,stage=g[0],ms=sum(values.get(k,0) for k in g[col]) if g[col] else None))
   total=sum(x['ms'] or 0 for x in rows if x['scene']==scene and x['method']==method)
   assert abs(total-sum(values.values()))<1e-6
   rows.append(dict(scene=scene,method=method,stage='Total GPU busy',ms=total))
 average=[]
 for stage in [g[0] for g in GROUPS]+['Total GPU busy']:
  row=dict(stage=stage)
  for method in ['scf-h8-wide','rt-balanced']:
   vs=[x['ms'] for x in rows if x['stage']==stage and x['method']==method]
   row[method]=statistics.mean(vs) if all(v is not None for v in vs) else None
  average.append(row)
 for name,data in [('functional-stages.csv',rows),('functional-average.csv',average)]:
  with (P/name).open('w') as f:
   w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n');w.writeheader();w.writerows(data)
 print(json.dumps(average,indent=2))
if __name__=='__main__':main()

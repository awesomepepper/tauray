"""Attribute Nsight Systems kernels and record static resources, not HW counters."""
import argparse,json,sqlite3,math,collections,statistics
from pathlib import Path

def analyze(path):
 db=sqlite3.connect(path);db.row_factory=sqlite3.Row
 strings=dict(db.execute('select id,value from StringIds'))
 ranges=[dict(r) for r in db.execute('select * from NVTX_EVENTS where end is not null')]
 for r in ranges:r['label']=r['text'] or strings.get(r['textId'],'')
 rt={r['correlationId']:dict(r) for r in db.execute('select * from CUPTI_ACTIVITY_KIND_RUNTIME')}
 gpu=next(dict(r) for r in db.execute('select * from TARGET_INFO_GPU') if '46fa602c' in r['uuid'])
 grouped=collections.defaultdict(list);stages=collections.defaultdict(list)
 for k0 in db.execute('select * from CUPTI_ACTIVITY_KIND_KERNEL order by start'):
  k=dict(k0);r=rt.get(k['correlationId']);opts=[v for v in ranges if r and v['globalTid']==r['globalTid'] and v['start']<=r['start']<=v['end']]
  innermost=min(opts,key=lambda x:x['end']-x['start'])['label'] if opts else 'unassigned'
  parent=[v for v in opts if v['label'].startswith(('h16::','prepare.','post.'))]
  stage=min(parent,key=lambda x:x['end']-x['start'])['label'] if parent else 'unassigned'
  name=strings[k['demangledName']];short=strings[k['shortName']];ms=(k['end']-k['start'])/1e6
  threads=k['blockX']*k['blockY']*k['blockZ'];warps=math.ceil(threads/32);shmem=k['staticSharedMemory']+k['dynamicSharedMemory']
  # Loose static upper bound, before resource allocation granularity and runtime stalls.
  caps=[gpu['maxBlocksPerSm'],gpu['maxWarpsPerSm']//warps]
  if shmem:caps.append(gpu['maxShmemPerSm']//shmem)
  if k['registersPerThread']:caps.append(gpu['maxRegistersPerSm']//(k['registersPerThread']*threads))
  static_upper=min(caps)*warps/gpu['maxWarpsPerSm']
  row=dict(stage=stage,range=innermost,kernel=short,demangled_name=name,ms=ms,registers_per_thread=k['registersPerThread'],threads_per_block=threads,
   shared_bytes_per_block=shmem,local_bytes_per_thread=k['localMemoryPerThread'],static_occupancy_upper_bound=static_upper,
   grid=[k['gridX'],k['gridY'],k['gridZ']])
  grouped[(stage,innermost,name)].append(row);stages[stage].append(ms)
 rows=[]
 for values in grouped.values():
  row=dict(values[0]);row.update(mean_ms=statistics.mean(v['ms'] for v in values),calls=len(values));row.pop('ms');rows.append(row)
 frames=[v for v in ranges if v['label'].startswith('replay_frame_')]
 api=collections.Counter()
 for r in rt.values():api[strings[r['nameId']]]+=1
 result=dict(gpu=gpu,frames=len(frames),scope='Nsight Systems CUDA+NVTX; no performance counters',
  stage_kernel_sum_ms_per_frame={k:sum(v)/len(frames) for k,v in stages.items()},
  kernels=sorted(rows,key=lambda x:-x['mean_ms']*x['calls']),runtime_api_counts=dict(api),
  caveats=['static occupancy is an upper bound, not achieved occupancy','bytes/nominal bandwidth and FLOPs/nominal peak are models, not counter measurements','cudaDeviceSynchronize duration overlaps GPU work; it is not all idle overhead'])
 path.with_suffix('.analysis.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result['stage_kernel_sum_ms_per_frame'],indent=2));print('malloc calls', {k:v for k,v in api.items() if 'Alloc' in k or 'Malloc' in k})
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('path',type=Path);a=p.parse_args();analyze(a.path)

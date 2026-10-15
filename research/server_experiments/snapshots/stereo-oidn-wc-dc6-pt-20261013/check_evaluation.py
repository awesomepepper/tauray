from common import *
from evaluate import cohort,RR,SPOT
def main():
    index=read(WC/'geometry-index.json')['samples'];mapping=read(OUT/'geometry-index.json')
    plan=read(SPOT/'plan.json');records={}
    def auth(r):
        if r['path'] not in records:
            assert sha(r['path'])==r['sha256'],r['path'];records[r['path']]=r['sha256']
    for st in plan['states'].values():
        name=st['name'];entry=index[st['source']['id']]
        if name in mapping['states']:assert mapping['states'][name]['key']==entry['key']
        else:
            auth(entry['ready']);auth(entry['capture']);ready=read(entry['ready']['path'])
            for f,h in ready['files'].items():auth(dict(path=str(Path(entry['ready']['path']).parent/f),sha256=h))
            mapping['states'][name]=entry
    write(OUT/'geometry-index.json',mapping)
    for layer in ('kitchen','oldnoise','newnoise','newpose'):
        samples,states,inputs,prior=cohort(layer)
        assert len(samples)==(160 if layer=='kitchen' else 120)
        for s in samples:
            m=read(inputs/s['id']/'complete.json');assert m['complete'] and m['sample']==s
            auth(m['input']);auth(states[s['state']]['source']['static_archive'])
        for gpu in (0,1):
            done=read(prior/f'gpu-{gpu}'/'complete.json');assert done['complete'];auth(done['results'])
        print('EVAL_INPUTS_AUTHENTICATED',layer,len(samples),flush=True)
    for p in [SPOT/'plan.json',SPOT/'source.json',RR/'evaluate_pt.py',RR/'evaluation-source.json']:records[str(p)]=sha(p)
    write(OUT/'audits/evaluation-data.json',dict(complete=True,pairs=520,records=records,geometry_states=len(mapping['states'])))
if __name__=='__main__':main()


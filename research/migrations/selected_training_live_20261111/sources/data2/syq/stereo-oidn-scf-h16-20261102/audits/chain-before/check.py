"""Read-only/mocked completion-gate tests; no GPU job dispatch."""
from unittest.mock import patch
from pathlib import Path
import copy,json
import dispatch as d

def fixture(stage='complete'):
    root=d.SOURCE;cp=str(root/'test-checkpoint.pth');digest='test-digest'
    out={root/'status.json':dict(stage=stage),
         root/'on/results/scf-h8-local-direct-on/status.json':dict(stage='complete',epoch=2000,checkpoint=cp,checkpoint_sha256=digest),
         root/'on/results-summary.json':dict(complete=True,epoch=2000,checkpoint=dict(path=cp,sha256=digest))}
    for cohort,n in (('kitchen',32),('oldnoise',24),('newnoise',24),('newpose',24)):
        out[root/'on/evaluation/epoch-2000'/cohort/'summary.json']=dict(complete=True,samples=list(range(n)),
            checkpoint=dict(sha256=digest),results={'scf-h8-local-direct-on':dict(pairs=n)})
    return out
passed=[]
for stage in ('formal-training','final-testing','paused','blocked'):
    with patch.object(d,'read',side_effect=lambda p:fixture(stage)[p]),patch.object(d,'sha',return_value='test-digest'):
        assert not d.completed(d.SOURCE,'scf-h8-local-direct-on')
    passed.append('reject_'+stage)
with patch.object(d,'read',side_effect=lambda p:fixture()[p]),patch.object(d,'sha',return_value='test-digest'):
    assert d.completed(d.SOURCE,'scf-h8-local-direct-on')
passed.append('accept_all_four_cohorts_and_matching_final_checkpoint')
for problem in ('wrong_epoch','wrong_hash','duplicate_samples','incomplete_test'):
    f=fixture();k=d.SOURCE/'on/evaluation/epoch-2000/kitchen/summary.json'
    if problem=='wrong_epoch':f[d.SOURCE/'on/results-summary.json']['epoch']=1999
    if problem=='wrong_hash':f[k]['checkpoint']['sha256']='wrong'
    if problem=='duplicate_samples':f[k]['samples']=[0]*32
    if problem=='incomplete_test':f[k]['complete']=False
    with patch.object(d,'read',side_effect=lambda p:f[p]),patch.object(d,'sha',return_value='test-digest'):
        try:d.completed(d.SOURCE,'scf-h8-local-direct-on')
        except AssertionError:pass
        else:raise AssertionError(problem)
    passed.append('reject_'+problem)
(d.P/'checks.json').write_text(json.dumps(dict(complete=True,tests=passed,gpu_jobs_started=False),indent=2)+'\n')
print('PASS',len(passed),'completion gate checks')

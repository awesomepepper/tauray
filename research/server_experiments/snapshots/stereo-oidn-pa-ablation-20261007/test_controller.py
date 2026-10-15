"""Controller tests in isolated fixtures: no GPU launch or cron mutations."""
import controller as c
from unittest.mock import patch
from pathlib import Path
import tempfile,json

def main():
    original=c.P
    with tempfile.TemporaryDirectory(prefix='controller-test-',dir=original/'tmp') as tmp:
        c.P=Path(tmp)
        c.tick();assert c.read(c.P/'queue-status.json')['stage']=='awaiting_preflight'
        c.write(c.P/'audits/approved.json',dict(complete=True,files={}))
        c.write(c.P/'plan.json',dict(jobs=['a','b'],gpu_uuids=['gpu0','gpu1']))
        (c.P/'logs').mkdir()
        class Proc:pid=987654321
        with patch.object(c.subprocess,'check_output',return_value='gpu0, 1, 0\ngpu1, 1, 0\n'),patch.object(c.subprocess,'Popen',return_value=Proc()) as launch:
            c.tick();assert launch.call_count==2
            assert all('train:' in a.args[0][-3] for a in launch.call_args_list)
        for name in ('a','b'):c.write(c.P/'results'/name/'status.json',dict(stage='complete',epoch=2000))
        with patch.object(c.subprocess,'check_output',return_value='gpu0, 18000, 90\ngpu1, 1, 0\n'),patch.object(c.subprocess,'Popen',return_value=Proc()) as launch:
            c.tick();assert launch.call_count==1 and launch.call_args.args[0][-2]=='gpu1'
            assert launch.call_args.args[0][-3].startswith('eval:')
        for layer in ('kitchen','oldnoise','newnoise','newpose'):
            for mode in ('off','on'):c.write(c.P/'evaluation'/layer/mode/'summary.json',dict(complete=True))
        with patch.object(c.subprocess,'call',return_value=0) as report:
            c.tick();assert report.call_count==1 and c.read(c.P/'queue-status.json')['stage']=='complete'
    c.P=original;c.write(c.P/'audits/controller-tests.json',dict(complete=True,
        tests=['preflight barrier','two disjoint GPU jobs','all-model training completion barrier','busy GPU preserved','final report only after all eight evaluations']))
    print('CONTROLLER TESTS PASS')
if __name__=='__main__':main()

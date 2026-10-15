"""Use existing pure-Python pytest without changing the training environment."""
import os,sys,json,time,xml.etree.ElementTree as ET
from pathlib import Path
P=Path(__file__).resolve().parent
os.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD']='1'
os.environ['TAURAY_STEREO_OIDN_WEIGHTS']='/data2/syq/weights/oidn-2.5.1/rt_hdr_calb_cnrm.tza'
import torch
assert '/data3/syq/mono-oidn-official-20260918/env/' in torch.__file__
sys.path.append('/data2/syq/envs/stereo-oidn-train/lib/python3.12/site-packages')
sys.path.insert(0,str(P/'code'))
import pytest
rc=pytest.main(['-q',str(P/'tests/test_scf_oidn.py'),'--basetemp='+str(P/'tmp/pytest'),
                '--junitxml='+str(P/'audits/model-tests.xml'),'-o','cache_dir='+str(P/'cache/pytest')])
assert rc==0
root=ET.parse(P/'audits/model-tests.xml').getroot()
cases=root.findall('.//testcase');assert len(cases)==11 and not root.findall('.//skipped')
(P/'audits/model-tests.json').write_text(json.dumps(dict(complete=True,tests=len(cases),skipped=0,
    python=sys.executable,torch=torch.__version__,torch_file=torch.__file__,pytest_file=pytest.__file__,unix=time.time()),indent=2)+'\n')

"""Exact CPU parity with versioned historical sources, in fresh processes."""
import json, os, subprocess, sys
from pathlib import Path
import pytest

@pytest.mark.parametrize('kind',['mono-ft','pa','c','pa-v','pa-w','pa-vw','scf','wc','dc6'])
def test_frozen_forward_initialization_and_optimizer_parity(kind):
    weights=os.environ.get('SERVER_OIDN_TEST_WEIGHTS')
    if not weights:pytest.skip('Set SERVER_OIDN_TEST_WEIGHTS for real-weight snapshot parity')
    worker=Path(__file__).with_name('server_snapshot_worker.py')
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'}
    results=[]
    for mode in ('frozen','integrated'):
        text=subprocess.check_output([sys.executable,str(worker),mode,kind,weights],env=env,text=True,timeout=90)
        results.append(json.loads(text.strip().splitlines()[-1]))
    assert results[0]==results[1], (kind,results)

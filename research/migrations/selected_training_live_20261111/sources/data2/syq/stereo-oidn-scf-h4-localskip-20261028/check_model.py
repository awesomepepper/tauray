from pathlib import Path
import sys,unittest,importlib.util,json,time,shutil
P=Path(__file__).resolve().parent
R=Path('/data2/syq/code/tauray-stereo-oidn-rig-replay-data/research/stereo_oidn')
repo='--repo' in sys.argv;sys.path.insert(0,str(R if repo else P/'code'))
spec=importlib.util.spec_from_file_location('local_skip_tests',R/'tests/test_scf_h4_localskip.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
suite=unittest.defaultTestLoader.loadTestsFromTestCase(m.TestLocalSkip)
result=unittest.TextTestRunner(verbosity=2).run(suite)
if not result.wasSuccessful():raise SystemExit(1)
assert not result.skipped
if not repo:shutil.copy2(R/'tests/test_scf_h4_localskip.py',P/'test_model.py')
(P/'audits'/('repo-model-tests.json' if repo else 'model-tests.json')).write_text(json.dumps(dict(complete=True,skipped=0,
    tests=result.testsRun,parameterized_checks=7,python=sys.executable,unix=time.time(),imported=sys.modules['stereo_oidn.scf_h4_localskip_model'].__file__),indent=2)+'\n')

"""Identical renderer launch, separate output and native-FT worker."""
import importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('previous_launcher',Path('/data2/syq/stereo-oidn-rt-comparison-20261021/live_run.py'))
launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
launcher.P=ROOT
if __name__=='__main__':launcher.main()

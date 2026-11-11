"""Reuse the original live worker with this deployment's experiment."""
from pathlib import Path
import sys,runpy
import experiment
sys.modules['experiment']=experiment
runpy.run_path(str(Path(__file__).resolve().parent.parent/'rtx4090-benchmark/worker.py'),run_name='__main__')

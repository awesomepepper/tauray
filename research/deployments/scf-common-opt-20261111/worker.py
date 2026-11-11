"""Run the unchanged benchmark worker with the local experiment imported first."""
from pathlib import Path
import sys
import runpy
import experiment

sys.modules['experiment'] = experiment
runpy.run_path(str(Path(__file__).resolve().parent.parent/'rtx4090-benchmark/worker.py'),run_name='__main__')

"""Reuse the exact validated Vulkan/CUDA bridge; replace only denoiser backend."""
from native_ft_common import *
import importlib.util
spec=importlib.util.spec_from_file_location('previous_worker',PRIOR/'worker.py')
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
worker.Denoiser=Denoiser
worker.assert_paused=assert_paused
if __name__=='__main__':worker.main()

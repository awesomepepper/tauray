"""Inference-only SCF H4->H4 adapter; same trained parameters and geometry.

Instantiate once after loading an FP16 CUDA eval model, then warm up for each
input/canvas shape. Inputs and SCFGeometry tensors must already be on that GPU.
This does not do exposure/PU/geometry preparation or inverse PU/output handling.
Compilation cold start is not part of reported steady-state timings.
Not for training. Frozen original code and checkpoints remain unchanged.
"""
import torch
from staged import Staged

class OptimizedH4Forward:
    def __init__(self, network):
        if network.training:
            raise ValueError('Call network.eval() first')
        self.adapter=Staged(network,packed_gather=True,batched_fusion=True,compile_parts=True)

    @torch.inference_mode()
    def __call__(self, inputs, geometry):
        if not inputs.is_cuda:
            raise ValueError('Inputs must already be on CUDA')
        with torch.autocast('cuda',dtype=torch.float16):
            return self.adapter(inputs,geometry)

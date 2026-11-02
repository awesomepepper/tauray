"""Opt-in exact camera-constant reuse, never reuse scene-dependent maps.

One updater/state/stream. The caller must not mutate the owned camera tensors.
Only bit-identical current metadata and dimensions take the hit path. Changed
metadata always passes the original validation and GPU midpoint calculation.
"""
import struct
import torch
from .inference_schedule import CameraUpdater

class GraphCameraUpdater(CameraUpdater):
    """Only midpoint SVD/inversion is captured; current matrices copied each call.

    First invocation warms up and captures, outside measured steady-state frames.
    This does not capture any pixel-dependent preprocessing or network operator.
    """
    def __init__(self,device):
        super().__init__(device,compiled=True,fast_pack=True)
        self.eager_fn=self.fn;self.fn=self.graph_midpoint;self.graph=None
    def graph_midpoint(self,iv):
        if self.graph is None:
            self.graph_input=iv.clone()
            warm=torch.cuda.Stream(device=self.device);warm.wait_stream(self.stream)
            with torch.cuda.stream(warm):
                for _ in range(3):self.eager_fn(self.graph_input)
            self.stream.wait_stream(warm);self.stream.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):self.graph_output=self.eager_fn(self.graph_input)
            self.graph=graph
        self.graph_input.copy_(iv)
        self.graph.replay()
        return self.graph_output

class ExactCameraCache:
    fields=('ip','iv','cp','cv','ip64','iv64','pv64','camera_info')
    def __init__(self,device,*,graph=False):
        self.updater=GraphCameraUpdater(device) if graph else CameraUpdater(device,compiled=True,fast_pack=True)
        self.signature=None;self.owner=None;self.values=None;self.hits=0;self.misses=0
    def __call__(self,p,cameras):
        if torch.is_grad_enabled():raise RuntimeError('Inference only')
        if torch.cuda.current_stream(self.updater.device)!=self.updater.stream:raise RuntimeError('Stream mismatch')
        if p.raw_xy.device!=self.updater.device:raise ValueError('Camera device mismatch')
        # Bytes distinguish signed zeros, and snapshot mutable JSON lists.
        arrays=[cameras[e][k] for e in ('left','right') for k in ('inverse_projection','inverse_view','projection','view')]
        if any(len(v)!=16 for v in arrays):raise ValueError('Expected 4x4 camera matrices')
        key=(p.h,p.w,p.padding,struct.pack('128d',*(v for a in arrays for v in a)))
        if self.owner is p and key==self.signature:
            for name,value in zip(self.fields,self.values):setattr(p,name,value)
            p.camera_updates+=1;self.hits+=1
            return p.camera_info
        self.signature=None
        result=self.updater(p,cameras)
        self.owner=p;self.values=tuple(getattr(p,k) for k in self.fields)
        self.signature=key;self.misses+=1
        return result

"""Same validated primitives for matched H4/H8/Mono comparisons.

Original networks remain the correctness oracle. Explicit FP16 CUDA inference
only; signed LocalSkip outputs and residual-vs-direct semantics are preserved.
"""
import torch
from .inference_h16 import H16Inference, NAMES
from .inference_h8 import H8Inference


class H8LocalInference(H16Inference):
    kind = 'h8'
    scale = 8
    source_channels = 64
    return_channels = 112
    source_pool = 'pool3'

    def __init__(self, net, pu, *, native_library, frontend_library, routing_library):
        if net.training or getattr(net, 'centering_scale', None) != 8 or getattr(net, 'branching_scale', None) != 8:
            raise ValueError('Expected eval SCF H8->H8')
        self._initialize(net, pu, native_library, frontend_library, routing_library,
                         net._trunk, getattr(net, '_fuse_native_h8', None))
        self.pool3 = self.pool

    encode = H8Inference.encode


class H4Inference(H16Inference):
    kind = 'h4'
    scale = 4
    source_channels = 48
    return_channels = 96
    source_pool = 'pool2'

    def __init__(self, net, pu, *, native_library, frontend_library, routing_library):
        if net.training or not any(c.__name__ == 'H4ReturnStereoCenterFusionOIDN' for c in type(net).__mro__):
            raise ValueError('Expected eval SCF H4->H4, not H4->H2')
        self._initialize(net, pu, native_library, frontend_library, routing_library,
                         None, getattr(net, '_fuse_native_h4', None))

    def encode(self, x):
        return self.encoder.encode(x)


class MonoInference:
    """Two independent eyes as batch=2, using identical optimized conv/tail."""
    def __init__(self, mono, pu, *, native_library, frontend_library, routing_library):
        from .inference_blocks import FusedBlocks
        from .inference_frontend import Front, Encoder
        from .inference_native_cuda import Native, H2, Tail
        from .inference_io_decoder import HWCH2, HWCTail
        from .inference_aligned_tail import AlignedDecoderTail
        if mono.training: raise ValueError('Expected eval Mono')
        self.native = Native(pu, native_library)
        self.front = Front(self.native.g['PU_NORM_SCALE'], True, frontend_library)
        self.blocks = FusedBlocks(mono)
        self.encoder = Encoder(self.blocks, True, True)
        self.h2 = H2(HWCH2(mono), self.native)
        self.tail = Tail(HWCTail(AlignedDecoderTail(mono)), self.native)

    def __call__(self, x, geometry=None, events=None, *, profile=False):
        if torch.is_grad_enabled(): raise RuntimeError('Inference only')
        def mark(i):
            if events is not None: events[i].record()
        def step(name, fn, *args):
            if not profile: return fn(*args)
            with torch.profiler.record_function('mono::' + name): return fn(*args)
        mark(0); f = step('encode', self.encoder.encode, x); mark(1)
        for i in (2, 3, 4): mark(i)
        r = step('center_trunk', self.blocks.trunk, f['pool2'].flatten(0, 1)); mark(5)
        for i in (6, 7, 8, 9): mark(i)
        r = r.reshape(x.shape[0], 2, *r.shape[1:])
        joined = step('join_h2', self.h2.base.join, r, f['pool1']); mark(10)
        decoded = step('decode_h2', self.h2, joined); mark(11)
        out = step('decode_h1', self.tail, decoded, f['input'].flatten(0, 1)); mark(12)
        return out.reshape(x.shape[0], 2, *out.shape[1:])

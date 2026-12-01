"""Opt-in SM86 FP16 H16 inference, including the trained LocalSkip-Direct.

Reuses the validated H8 native frontend, routing and decoder primitives.
No checkpoint conversion, training-path change, fastMath or extra ReLU.
"""
import torch
from torch.nn import functional as F
from .inference_h8 import H8Inference, OPTIONS
from .inference_blocks import FusedBlocks
from .inference_aligned_tail import AlignedDecoderTail
from .inference_io_decoder import HWCH2, HWCTail, join_hwc
from .inference_native_cuda import Native, H2, Tail
from .inference_frontend import Front, Encoder
from .inference_routing import Routing, H8RoutingForward

NAMES = ('encode', 'importance', 'splat', 'fusion', 'center_trunk', 'gather',
         'local_fusion', 'native_h8', 'native_h4', 'join_h2', 'decode_h2', 'decode_h1')


class H16Inference(H8Inference):
    kind = 'h16'
    scale = 16
    source_channels = 80
    return_channels = 96
    source_pool = 'pool4'

    def __init__(self, net, pu, *, native_library, frontend_library, routing_library):
        if net.training or getattr(net, 'centering_scale', None) != 16 or getattr(net, 'branching_scale', None) != 16:
            raise ValueError('Expected an eval SCF H16->H16 network')
        self._initialize(net, pu, native_library, frontend_library, routing_library,
                         net._trunk, getattr(net, '_fuse_native_h16', None))

    def _initialize(self, net, pu, native_library, frontend_library, routing_library, trunk, local, tail_factory=None):
        if next(net.parameters()).dtype != torch.float16:
            raise ValueError('Expected FP16 inference weights')
        self.net = net
        self.native = Native(pu, native_library)
        self.front = Front(self.native.g['PU_NORM_SCALE'], padded=True, library=frontend_library)
        self.blocks = FusedBlocks(net.mono)
        self.encoder = Encoder(self.blocks, padded=True, fused_pool=True)
        self.h2 = H2(HWCH2(net.mono), self.native)
        self.tail = (Tail(HWCTail(AlignedDecoderTail(net.mono)), self.native)
                     if tail_factory is None else tail_factory(net.mono, self.native))
        self.importance = torch.compile(self._importance, fullgraph=True, options=OPTIONS)
        self.fusion = torch.compile(self._fusion, fullgraph=True, options=OPTIONS)
        self.trunk = torch.compile(trunk, fullgraph=True, options=OPTIONS) if trunk is not None else self.blocks.trunk
        self.pool = torch.compile(lambda x: F.max_pool2d(x, 2, 2).contiguous(), fullgraph=True, options=OPTIONS)
        self.decoder_weights = {
            level: [(m.weight.detach().contiguous(memory_format=torch.channels_last),
                     m.bias.detach().contiguous()) for m in layers]
            for level, layers in ((8, (net.mono.dec_conv4a, net.mono.dec_conv4b)),
                                  (4, (net.mono.dec_conv3a, net.mono.dec_conv3b)))}
        # Keep the trained final local convolution SIGNED (no residual/ReLU).
        self.local = torch.compile(local, fullgraph=True, options=OPTIONS) if local is not None else None
        self.routing = Routing(routing_library)
        self._ratio_key = self._ratio_value = None

    canvas_ratio = H8RoutingForward.canvas_ratio

    def encode(self, x):
        front = self.encoder.encode(x)
        p = front['pool2'].flatten(0, 1)
        for level, conv in ((3, 'enc_conv3'), (4, 'enc_conv4')):
            p = self.pool(self.blocks.conv(conv, self.blocks.layout(p)))
            front['pool' + str(level)] = p.reshape(x.shape[0], 2, *p.shape[1:])
        return front

    def decode(self, returned, skip, level):
        x = join_hwc(returned.flatten(0, 1), skip.flatten(0, 1))
        for w, bias in self.decoder_weights[level]:
            x = self.native.conv(x, w, bias, True, 2)
        return x.reshape(returned.shape[0], 2, *x.shape[1:])

    def __call__(self, x, geometry, events=None, *, profile=False):
        if torch.is_grad_enabled():
            raise RuntimeError('Inference only')
        if x.ndim != 5 or x.shape[1:3] != (2, 16) or tuple(x.shape[-2:]) != geometry.image_size:
            raise ValueError('Expected zero-padded [B,2,16,H,W] matching geometry')
        b, _, _, h, w = x.shape
        ch, cw = geometry.center_size or geometry.image_size
        if any(v % 16 for v in (h, w, ch, cw)):
            raise ValueError('H16 input/canvas must be aligned')
        s = self.scale
        source = geometry.levels[s]
        if source.grid.shape != (b, 2, h//s, w//s, 2):
            raise ValueError('Geometry must be freshly sampled at the source-level centers')
        if events is not None and len(events) != len(NAMES) + 1:
            raise ValueError('Wrong number of stage events')
        def mark(i):
            if events is not None: events[i].record()
        def step(name, fn, *args):
            if not profile: return fn(*args)
            with torch.profiler.record_function(self.kind + '::' + name): return fn(*args)
        mark(0)
        front = step('encode', self.encode, x); features = front[self.source_pool]; mark(1)
        ratio = self.canvas_ratio(source.grid, geometry.image_size, (ch, cw))
        logits = step('importance', self.importance, source, features, ratio); mark(2)
        routed, support = step('splat', self.routing.splat, features.flatten(0, 1),
            source.grid.flatten(0, 1), source.valid.flatten(0, 1), logits, (ch//s, cw//s))
        routed = routed.reshape(b, 2, self.source_channels, ch//s, cw//s)
        support = support.reshape(b, 2, 1, ch//s, cw//s); mark(3)
        center, coverage = step('fusion', self.fusion, routed, support); mark(4)
        center = step('center_trunk', self.trunk, center); mark(5)
        r = step('gather', self.routing.gather, center, coverage, source.grid, source.valid, features.dtype); mark(6)
        if self.local is not None:
            if s == 4: r = step('local_fusion', self.local, r, features)
            else: r = step('local_fusion', self.local, r.flatten(0, 1), features.flatten(0, 1)).reshape(b, 2, self.return_channels, h//s, w//s)
        mark(7)
        if s >= 16: r = step('native_h8', self.decode, r, front['pool3'], 8)
        mark(8)
        if s >= 8: r = step('native_h4', self.decode, r, front['pool2'], 4)
        mark(9)
        joined = step('join_h2', self.h2.base.join, r, front['pool1']); mark(10)
        decoded = step('decode_h2', self.h2, joined); mark(11)
        output = step('decode_h1', self.tail, decoded, front['input'].flatten(0, 1)); mark(12)
        return output.reshape(b, 2, *output.shape[1:])

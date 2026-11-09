"""Opt-in H2->H2 WideCanvas inference; unchanged trained architecture/weights.

Pool1 32ch splat, central OIDN trunk through dec_conv2b, 64ch gather,
then only the full-resolution decoder in native-eye coordinates.
Uses the same validated SM86 FP16 frontend/routing/CUTLASS tail as H8/H16.
"""
import torch
from .inference_h8 import H8Inference, OPTIONS
from .inference_blocks import FusedBlocks
from .inference_frontend import Front, Encoder
from .inference_native_cuda import Native, H2, Tail
from .inference_io_decoder import HWCH2, HWCTail, join_hwc
from .inference_aligned_tail import AlignedDecoderTail
from .inference_routing import Routing, H8RoutingForward

NAMES = ('encode', 'importance', 'splat', 'fusion', 'center_trunk', 'gather', 'decode_h1')


class H2Inference(H8Inference):
    kind = 'h2'
    scale = 2
    source_channels = 32
    return_channels = 64

    def __init__(self, net, pu, *, native_library, frontend_library, routing_library):
        if net.training or getattr(net, 'centering_scale', None) != 2 or getattr(net, 'branching_scale', None) != 2:
            raise ValueError('Expected an eval SCF H2->H2 model')
        if hasattr(net, 'local_fusion'):
            raise ValueError('H2 LocalSkip requires a separate adapter')
        if next(net.parameters()).dtype != torch.float16:
            raise ValueError('Expected FP16 CUDA model')
        self.net = net
        self.native = Native(pu, native_library)
        self.front = Front(self.native.g['PU_NORM_SCALE'], padded=True, library=frontend_library)
        self.blocks = FusedBlocks(net.mono)
        self.encoder = Encoder(self.blocks, padded=True, fused_pool=True)
        self.h2 = H2(HWCH2(net.mono), self.native)
        self.tail = Tail(HWCTail(AlignedDecoderTail(net.mono)), self.native)
        self.importance = torch.compile(self._importance, fullgraph=True, options=OPTIONS)
        self.fusion = torch.compile(self._fusion, fullgraph=True, options=OPTIONS)
        self.routing = Routing(routing_library)
        self._ratio_key = self._ratio_value = None

    canvas_ratio = H8RoutingForward.canvas_ratio

    def encode(self, x):
        # Do not run Encoder.encode: it would unnecessarily compute eye pool2.
        w, bias, stride, pad, dil, groups = self.encoder.first
        p = self.blocks.layout(x.flatten(0, 1))
        p = torch.ops.aten.cudnn_convolution_relu.default(p, w, bias, stride, pad, dil, groups)
        p = self.blocks.conv('enc_conv1', p)
        _, p = self.encoder.pool1(p)
        return p.reshape(x.shape[0], 2, *p.shape[1:])

    def center_trunk(self, center):
        pool2 = self.blocks.pool(self.blocks.conv('enc_conv2', self.blocks.layout(center)))
        h4 = self.blocks.trunk(pool2)
        # The pool1 skip belongs to the CENTER canvas, not to either eye.
        return self.h2(join_hwc(h4, center))

    def __call__(self, x, geometry, events=None, *, profile=False):
        if torch.is_grad_enabled():
            raise RuntimeError('Inference only')
        if x.ndim != 5 or x.shape[1:3] != (2, 16) or tuple(x.shape[-2:]) != geometry.image_size:
            raise ValueError('Expected zero-padded [B,2,16,H,W] input')
        b, _, _, h, w = x.shape
        ch, cw = geometry.center_size or geometry.image_size
        if any(v % 16 for v in (h, w, ch, cw)):
            raise ValueError('Input/canvas must align to the OIDN trunk')
        source = geometry.levels[2]
        if source.grid.shape != (b, 2, h//2, w//2, 2):
            raise ValueError('Expected fresh H2 geometry, not a resized H4 grid')
        if events is not None and len(events) != len(NAMES)+1:
            raise ValueError('Wrong number of timing events')
        def mark(i):
            if events is not None: events[i].record()
        def step(name, fn, *args):
            if not profile: return fn(*args)
            with torch.profiler.record_function('h2::'+name): return fn(*args)
        mark(0)
        features = step('encode', self.encode, x); mark(1)
        ratio = self.canvas_ratio(source.grid, (h, w), (ch, cw))
        logits = step('importance', self.importance, source, features, ratio); mark(2)
        routed, support = step('splat', self.routing.splat, features.flatten(0, 1),
            source.grid.flatten(0, 1), source.valid.flatten(0, 1), logits, (ch//2, cw//2))
        routed = routed.reshape(b, 2, 32, ch//2, cw//2)
        support = support.reshape(b, 2, 1, ch//2, cw//2); mark(3)
        center, coverage = step('fusion', self.fusion, routed, support); mark(4)
        center = step('center_trunk', self.center_trunk, center); mark(5)
        returned = step('gather', self.routing.gather, center, coverage, source.grid, source.valid, features.dtype); mark(6)
        output = step('decode_h1', self.tail, returned.flatten(0, 1), x[:, :, :9].flatten(0, 1)); mark(7)
        return output.reshape(b, 2, *output.shape[1:])

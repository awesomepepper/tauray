"""Native-eye PU-domain K5 filtering. Offset k = (dy+2)*5+(dx+2).

Production CUDA fuses masked softmax and RGB gathering without an unfold tensor.
It retains logits, RGB, output and one FP32 log-normalizer per pixel for backward;
it does NOT fuse the predictor or eliminate the full logits tensor.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

OFFSETS = tuple((dy, dx) for dy in range(-2, 3) for dx in range(-2, 3))


def reference(logits, color, return_weights=False):
    """Small-image differentiable oracle; double supported for gradcheck only."""
    b, _, h, w = color.shape
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=color.device.type, enabled=False):
        valid = F.unfold(torch.ones((1, 1, h, w), device=color.device, dtype=dtype),
                         5, padding=2).reshape(1, 25, h, w).bool()
        weights = logits.to(dtype).masked_fill(~valid, -torch.inf).softmax(1)
        neighbors = F.unfold(color.to(dtype), 5, padding=2).reshape(b, 3, 25, h, w)
        out = (weights[:, None] * neighbors).sum(2)
    return (out, weights) if return_weights else out


@triton.jit
def _forward(L, C, Y, Z, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    b = tl.program_id(1)
    k = tl.arange(0, 32)
    yy, xx = p // W, p % W
    ny = yy[None, :] + k[:, None] // 5 - 2
    nx = xx[None, :] + k[:, None] % 5 - 2
    valid = (k[:, None] < 25) & (p[None, :] < H*W) & (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
    l = tl.load(L + (b*25 + k[:, None])*H*W + p[None, :], valid, other=-float('inf')).to(tl.float32)
    maximum = tl.max(l, axis=0)
    maximum = tl.where(p < H*W, maximum, 0.)
    e = tl.exp(l - maximum[None, :])
    denom = tl.sum(e, axis=0)
    weights = e / tl.where(denom > 0, denom, 1.)[None, :]
    tl.store(Z + b*H*W + p, maximum + tl.log(denom), p < H*W)
    for c in tl.static_range(3):
        rgb = tl.load(C + (b*3+c)*H*W + ny*W+nx, valid, other=0.).to(tl.float32)
        out = tl.sum(weights*rgb, axis=0)
        tl.store(Y + (b*3+c)*H*W+p, out, p < H*W)


@triton.jit
def _back_logits(L, C, Y, Z, G, DL, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    b = tl.program_id(1)
    k = tl.arange(0, 32)
    ny = p[None, :]//W + k[:, None]//5-2
    nx = p[None, :]%W + k[:, None]%5-2
    valid = (k[:, None]<25) & (p[None, :]<H*W) & (ny>=0) & (ny<H) & (nx>=0) & (nx<W)
    z = tl.load(Z+b*H*W+p, p<H*W, other=0.)
    l = tl.load(L+(b*25+k[:, None])*H*W+p[None, :], valid, other=-float('inf')).to(tl.float32)
    weights = tl.exp(l-z[None, :])
    dot = tl.full((32, BLOCK), 0., tl.float32)
    for c in tl.static_range(3):
        rgb = tl.load(C+(b*3+c)*H*W+ny*W+nx, valid, other=0.).to(tl.float32)
        y = tl.load(Y+(b*3+c)*H*W+p, p<H*W, other=0.)
        g = tl.load(G+(b*3+c)*H*W+p, p<H*W, other=0.).to(tl.float32)
        dot += g[None, :]*(rgb-y[None, :])
    tl.store(DL+(b*25+k[:, None])*H*W+p[None, :], weights*dot,
             (k[:, None]<25) & (p[None, :]<H*W))


@triton.jit
def _back_color(L, Z, G, DC, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    # Reverse gather: each input pixel receives gradients from p-delta.
    # No atomics, no eye/batch crossing, and the full halo is always available.
    p = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    b = tl.program_id(1)
    k = tl.arange(0, 32)
    qy = p[None, :]//W - (k[:, None]//5-2)
    qx = p[None, :]%W - (k[:, None]%5-2)
    valid = (k[:, None]<25) & (p[None, :]<H*W) & (qy>=0) & (qy<H) & (qx>=0) & (qx<W)
    q = qy*W+qx
    l = tl.load(L+(b*25+k[:, None])*H*W+q, valid, other=-float('inf')).to(tl.float32)
    z = tl.load(Z+b*H*W+q, valid, other=0.)
    weights = tl.exp(l-z)
    for c in tl.static_range(3):
        g = tl.load(G+(b*3+c)*H*W+q, valid, other=0.).to(tl.float32)
        tl.store(DC+(b*3+c)*H*W+p, tl.sum(weights*g, axis=0), p<H*W)


class _Filter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, color):
        logits, color = logits.contiguous(), color.contiguous()
        b, _, h, w = color.shape
        out = torch.empty_like(color, dtype=torch.float32)
        z = torch.empty((b, h, w), device=color.device, dtype=torch.float32)
        _forward[(triton.cdiv(h*w, 64), b)](logits, color, out, z, h, w, 64,
                                         enable_fp_fusion=False)
        ctx.save_for_backward(logits, color, out, z)
        return out

    @staticmethod
    def backward(ctx, grad):
        logits, color, out, z = ctx.saved_tensors
        grad = grad.contiguous()
        b, _, h, w = color.shape
        dl = torch.empty_like(logits) if ctx.needs_input_grad[0] else None
        dc = torch.empty_like(color) if ctx.needs_input_grad[1] else None
        grid = (triton.cdiv(h*w, 64), b)
        if dl is not None:
            _back_logits[grid](logits, color, out, z, grad, dl, h, w, 64, enable_fp_fusion=False)
        if dc is not None:
            _back_color[grid](logits, z, grad, dc, h, w, 64, enable_fp_fusion=False)
        return dl, dc


def apply_kernel5(logits, color):
    if (logits.ndim != 4 or color.ndim != 4 or color.shape[1] != 3 or
            logits.shape != (color.shape[0], 25, *color.shape[-2:])):
        raise ValueError('Expected logits [B,25,H,W] and native RGB [B,3,H,W]')
    if not logits.is_cuda or logits.device != color.device:
        raise ValueError('Production filter requires same-device CUDA tensors; use reference for CPU tests')
    if logits.dtype not in (torch.float16, torch.float32, torch.bfloat16) or color.dtype not in (torch.float16, torch.float32, torch.bfloat16):
        raise ValueError('Production filter uses FP32 arithmetic with FP16/BF16/FP32 inputs')
    return _Filter.apply(logits, color)

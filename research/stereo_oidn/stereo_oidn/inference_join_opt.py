"""Opt-in decoder joins for SM89; exact copies with unchanged convolution math.

NHWC inputs benefit from adjacent output stores; NCHW skips require wider
pixel/channel tiles to retain coalesced loads. Inputs retain their actual
strides, including the nine-channel view of a padded frontend. Other shapes
keep the reference policy.
"""
from types import MethodType
import torch
import triton
from .inference_io_decoder import _join, _join_tiled, join_hwc as reference_join


def join_hwc(a, b, pad=0):
    if torch.is_grad_enabled():
        raise RuntimeError('Decoder joins are inference-only')
    assert a.ndim == b.ndim == 4 and a.shape[0] == b.shape[0]
    assert a.shape[-2]*2 == b.shape[-2] and a.shape[-1]*2 == b.shape[-1]
    assert a.dtype == b.dtype == torch.float16 and a.is_cuda and a.device == b.device
    assert isinstance(pad, int) and pad >= 0
    n, cb, h, w = b.shape
    ca = a.shape[1]
    co = ca + cb + pad
    shape = (n,ca,cb,h,w,pad)
    flat = tiled = None
    if shape == (2,64,9,1760,1680,7) and a.stride(1)==b.stride(1)==1:
        flat = (512,4)
    elif shape == (2,96,32,880,840,0):
        if a.stride(1)==b.stride(1)==1:flat=(512,4)
        else:tiled=(128,128,4)
    elif shape == (2,112,48,440,420,0):
        flat = (1024,8) if a.stride(1)==1 else (2048,8)
    elif shape == (2,96,64,220,210,0):
        tiled = (32,16,4)
    else:
        return reference_join(a,b,pad)
    out = torch.empty((n,co,h,w),device=a.device,dtype=a.dtype,memory_format=torch.channels_last)
    if flat:
        block,warps=flat
        _join[(triton.cdiv(n*h*w*co,block),)](
            a,b,out,h,w,ca,cb,co,*a.stride(),*b.stride(),n,block,num_warps=warps)
    else:
        bp,bc,warps=tiled
        _join_tiled[(triton.cdiv(h*w,bp),triton.cdiv(co,bc),n)](
            a,b,out,h,w,ca,cb,co,*a.stride(),*b.stride(),bp,bc,num_warps=warps)
    return out


class DecoderJoins:
    """Per-adapter switch, keeping the reference available for paired validation."""
    def __init__(self, adapter):
        if adapter.scale not in (4,8,16):
            raise ValueError('Expected H4/H8/H16 SCF adapter')
        if torch.cuda.get_device_capability(adapter.tail.base.w1.device) != (8,9):
            raise ValueError('This launch policy is validated for SM89 only')
        self.enabled = True
        self.validate = False
        self.checked = []
        self.adapter = adapter
        adapter.tail.base.prep = lambda h2,raw: self.join(h2,raw,7)
        adapter.h2.base.join = lambda returned,local: self.join(returned.flatten(0,1),local.flatten(0,1))

        def decode(ad, returned, skip, level):
            x = self.join(returned.flatten(0,1),skip.flatten(0,1))
            for weight,bias in ad.decoder_weights[level]:
                x = ad.native.conv(x,weight,bias,True,2)
            return x.reshape(returned.shape[0],2,*x.shape[1:])
        adapter.decode = MethodType(decode, adapter)

    def join(self, a, b, pad=0):
        if not self.enabled:
            return reference_join(a,b,pad)
        result = join_hwc(a,b,pad)
        if self.validate:
            expected = reference_join(a,b,pad)
            assert torch.equal(result,expected), 'Decoder join changed live activations'
            self.checked.append(dict(a=list(a.shape),b=list(b.shape),a_stride=list(a.stride()),
                                     b_stride=list(b.stride()),pad=pad,exact=True))
        return result

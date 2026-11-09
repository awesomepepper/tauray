import unittest
import torch
from stereo_oidn.scf_guided_variants import GuidedHeadVariant, from_local_checkpoint_network
from stereo_oidn.scf_h8_localskip_model import H8LocalSkipDirectOIDN

def check_head_training_and_signed_output(variant,params):
    torch.set_num_threads(2)
    head=GuidedHeadVariant(variant)
    assert sum(p.numel() for p in head.parameters())==params
    x=torch.randn(2,64,8,12,requires_grad=True)
    raw=torch.randn(2,9,16,24,requires_grad=True)
    opt=torch.optim.Adam(head.parameters(),lr=1e-3)
    before=head.conv.weight.detach().clone()
    y=head(x,raw)
    assert y.shape==(2,3,16,24)
    y.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    opt.step();assert not torch.equal(before,head.conv.weight)
    with torch.no_grad():
        head.project.weight.zero_();head.project.bias.fill_(-1)
    assert torch.equal(head(x,raw),torch.full_like(y,-1))

def check_strict_parent_copy_and_roundtrip(variant):
    torch.set_num_threads(2);source=H8LocalSkipDirectOIDN()
    net,record=from_local_checkpoint_network(source,variant=variant)
    old=source.state_dict();new=net.state_dict()
    for k,v in new.items():
        if not k.startswith('mono.guided_head.'):assert torch.equal(v,old[k])
    assert record['copied_tensors']==38
    clone,_=from_local_checkpoint_network(source,variant=variant)
    clone.load_state_dict(new,strict=True)
    assert all(torch.equal(v,clone.state_dict()[k]) for k,v in new.items())
    assert not hasattr(net.mono,'dec_conv1a')

class GuidedVariantsTest(unittest.TestCase):
    def test_heads(self):
        for variant,params in [('wide64',58444),('deep64-32',76524)]:
            with self.subTest(variant=variant):check_head_training_and_signed_output(variant,params)
    def test_copy(self):
        for variant in ('wide64','deep64-32'):
            with self.subTest(variant=variant):check_strict_parent_copy_and_roundtrip(variant)

if __name__=='__main__':unittest.main()

import unittest
import torch
from torch.nn import functional as F
from stereo_oidn.scf_reconstruction_heads import ReconstructionHead, from_local_checkpoint_network
from stereo_oidn.scf_h8_localskip_model import H8LocalSkipDirectOIDN
from stereo_oidn.scf_geometry import build_scf_geometry, midpoint_camera


class ReconstructionHeadsTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_icnr_phases_nearest_equivalence_and_trainability(self):
        head = ReconstructionHead('hybrid16')
        w = head.conv.weight
        for phase in range(4):
            self.assertTrue(torch.equal(w[phase::4], w[::4]))
        self.assertTrue(torch.equal(head.conv.bias, torch.zeros_like(head.conv.bias)))
        x = torch.randn(2, 100, 8, 12)
        actual = F.pixel_shuffle(F.relu(head.conv(x)), 2)
        expected = F.interpolate(F.relu(F.conv2d(x, w[::4], head.conv.bias[::4], padding=1)),
                                 scale_factor=2, mode='nearest')
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        opt = torch.optim.SGD(head.conv.parameters(), lr=1e-3)
        # Only one spatial phase is supervised: equal initial values must NOT
        # impose tied parameters or prevent phase-specific learning.
        actual[..., ::2, ::2].sum().backward()
        opt.step()
        self.assertFalse(torch.equal(w[0::4], w[1::4]))

    def test_forward_backward_and_signed_output(self):
        for variant, params in [('hybrid16', 61715), ('full32', 31171)]:
            with self.subTest(variant=variant):
                head = ReconstructionHead(variant)
                self.assertEqual(sum(p.numel() for p in head.parameters()), params)
                h2 = torch.randn(2, 64, 8, 12, requires_grad=True)
                raw = torch.randn(2, 9, 16, 24, requires_grad=True)
                opt = torch.optim.Adam(head.parameters(), lr=1e-3)
                before = head.conv.weight.detach().clone()
                output = head(h2, raw)
                self.assertEqual(output.shape, (2, 3, 16, 24))
                output.square().mean().backward()
                for p in [*head.parameters(), h2, raw]:
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all())
                opt.step()
                self.assertFalse(torch.equal(before, head.conv.weight))
                with torch.no_grad():
                    head.project.weight.zero_()
                    head.project.bias.fill_(-1)
                self.assertTrue(torch.equal(head(h2, raw), torch.full_like(output, -1)))
                with self.assertRaises(ValueError):
                    head(h2, raw[..., :-1])

    def test_parent_copy_and_deterministic_roundtrip(self):
        source = H8LocalSkipDirectOIDN()
        original = {k: v.clone() for k, v in source.state_dict().items()}
        for variant in ('hybrid16', 'full32'):
            with self.subTest(variant=variant):
                net, record = from_local_checkpoint_network(source, variant=variant)
                self.assertEqual(record['copied_tensors'], 38)
                state = net.state_dict()
                for k, v in state.items():
                    if not k.startswith('mono.guided_head.'):
                        self.assertTrue(torch.equal(v, original[k]))
                clone, _ = from_local_checkpoint_network(source, variant=variant)
                for k, v in state.items():
                    self.assertTrue(torch.equal(v, clone.state_dict()[k]))
                clone.load_state_dict(state, strict=True)
                self.assertFalse(hasattr(net.mono, 'dec_conv1a'))
        for k, v in source.state_dict().items():
            self.assertTrue(torch.equal(v, original[k]))

    def test_full_network_backward_and_eye_swap(self):
        h, w = 64, 96
        p = torch.tensor([[1., 0, 0, 0], [0, 1., 0, 0],
                          [0, 0, -100/99.99, -1/99.99], [0, 0, -1., 0]])
        p = p.expand(1, 2, 4, 4).clone()
        v = torch.eye(4).expand(1, 2, 4, 4).clone()
        cp, cv = midpoint_camera(p, v)
        g = build_scf_geometry(torch.full((1, 2, 1, h, w), 2.),
                               torch.linalg.inv(p), v, cp, cv,
                               scales=(8,), canvas_padding=(16, 16))
        x = torch.rand(1, 2, 9, h, w)
        for variant in ('hybrid16', 'full32'):
            with self.subTest(variant=variant):
                net, _ = from_local_checkpoint_network(H8LocalSkipDirectOIDN(), variant=variant)
                with torch.no_grad():
                    y, debug = net.eval()(x, g, return_debug=True)
                    self.assertEqual(y.shape, (1, 2, 3, h, w))
                    self.assertEqual(debug['output_head'], variant)
                    torch.testing.assert_close(net(x.flip(1), g.swapped()).flip(1), y,
                                               atol=3e-5, rtol=3e-5)
                net.train()(x, g).square().mean().backward()
                for p in net.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all())


if __name__ == '__main__':
    unittest.main()

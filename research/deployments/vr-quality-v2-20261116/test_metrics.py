import unittest
import core as c
import torch

class Metrics(unittest.TestCase):
    def test_error_relationships(self):
        x=torch.tensor([1.,-1.,1.,-1.]);mask=torch.ones(4,dtype=torch.bool)
        for y,bce,nbi,rho in ((x,0,0,1),(-x,4,2,-1),(torch.tensor([1.,1.,-1.,-1.]),2,1,0),(2*x,1,.2,1)):
            s=c.finish_moments(c.moments(x,y,mask))
            self.assertAlmostEqual(s['bce_asinh'],bce);self.assertAlmostEqual(s['nbi_asinh'],nbi);self.assertAlmostEqual(s['rho_asinh'],rho)
    def test_empty_mask_not_perfect_score(self):
        z=torch.zeros(2);r=c.finish_moments(c.moments(z,z,torch.zeros(2,dtype=torch.bool)))
        self.assertIsNone(r['bce_asinh']);self.assertIsNone(r['nbi_asinh']);self.assertIsNone(r['rho_asinh'])
    def test_bilinear_identity_and_half_difference(self):
        h,w=c.H,c.W;oh,ow=c.old.H,c.old.W;c.H=c.old.H=4;c.W=c.old.W=5
        try:
            camera={k:torch.eye(4).reshape(-1).tolist() for k in ('projection','inverse_projection','view','inverse_view')}
            g=dict(depth=torch.full((1,4,5),.5,device='cuda'),flat_normal=torch.zeros((3,4,5),device='cuda'),material=torch.zeros((4,4,5),device='cuda'),key=torch.ones((2,4,5),device='cuda',dtype=torch.int32));g['flat_normal'][2]=1
            m=c.mapping(g,g,camera,camera);a=torch.rand((3,4,5),device='cuda');v=m['valid']
            self.assertGreater(int(v.sum()),5);self.assertLess(float((c.warp(a,m)-a)[:,v].abs().max()),1e-5)
            pair=torch.stack((a,a));r=c.pair_scores(pair,pair,m,0,.5)
            self.assertEqual(r['bce_asinh'],0);self.assertEqual(r['stereo_difference_mse'],0)
            self.assertEqual(c.noise_stereo(pair,pair,m,0,.5),0)
            self.assertEqual(c.noise_temporal(pair,pair,pair,pair,m,0,.5),0)
        finally:c.H=h;c.W=w;c.old.H=oh;c.old.W=ow

if __name__=='__main__':unittest.main()

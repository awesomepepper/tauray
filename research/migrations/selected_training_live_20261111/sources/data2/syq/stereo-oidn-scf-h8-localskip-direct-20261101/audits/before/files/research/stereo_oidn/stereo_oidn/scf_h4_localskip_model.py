"""SCF-H4 LocalSkip Direct/Residual: native pool2 bypass, one center trunk.

Identical fusion capacity: 3x3 144->96, ReLU, 3x3 96->96, signed output.
Both start as the original SCF on its nonnegative post-ReLU gathered features.
Direct uses identity initialization; residual uses a zero final layer.
No private deep trunks, no final ReLU, no new reliability gate.
"""
import torch
from torch import nn
from .scf_h4_model import H4ReturnStereoCenterFusionOIDN

DIRECT_ID='centered-trunk-h4-h4-scf-local-direct-splat'
RESIDUAL_ID='centered-trunk-h4-h4-scf-local-residual-splat'

class H4LocalSkipBase(H4ReturnStereoCenterFusionOIDN):
    residual=False

    @property
    def local_skip_scales(self):
        return (1,2,4)

    def __init__(self, mono=None):
        super().__init__(mono)
        self.local_fusion=nn.Sequential(nn.Conv2d(144,96,3,padding=1),nn.ReLU(),nn.Conv2d(96,96,3,padding=1))
        with torch.no_grad():
            nn.init.dirac_(self.local_fusion[0].weight)
            nn.init.zeros_(self.local_fusion[0].bias)
            if self.residual:nn.init.zeros_(self.local_fusion[2].weight)
            else:nn.init.dirac_(self.local_fusion[2].weight)
            nn.init.zeros_(self.local_fusion[2].bias)

    def _fuse_native_h4(self, returned_h4, local_pool2):
        b,e,c,h,w=returned_h4.shape
        if c!=96 or local_pool2.shape!=(b,e,48,h,w):
            raise ValueError('Expected native H4 center96 + pool2-48')
        joined=torch.cat((returned_h4,local_pool2),2).flatten(0,1)
        update=self.local_fusion(joined).reshape(b,e,96,h,w)
        return returned_h4+update if self.residual else update

    def forward(self,value,geometry=None,*,return_debug=False,route_mode='splat'):
        result=super().forward(value,geometry,return_debug=return_debug,route_mode=route_mode)
        if return_debug:
            y,d=result
            d.update(path='scf-h4-local-'+('residual' if self.residual else 'direct')+'-v1',
                     native_h4_skip=True,local_fusion_input_channels=144,local_fusion_output_channels=96,
                     local_fusion_residual=self.residual,local_skip_scales=(1,2,4))
            return y,d
        return result

class H4LocalSkipDirectOIDN(H4LocalSkipBase):
    residual=False

class H4LocalSkipResidualOIDN(H4LocalSkipBase):
    residual=True

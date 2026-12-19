from geoseg.models.PyramidMamba import PyramidMamba
import torch

m = PyramidMamba(
    use_region_boundary_graph=True,
    use_x0_cascade_graph=True,
    use_x0_boundary=True,
    ndsm_fusion_mode='logit_residual',
    pretrained=False,
)
x = torch.randn(1, 3, 1024, 1024)
n = torch.rand(1, 1, 1024, 1024)
with torch.no_grad():
    y0 = m(x)
    y1 = m(x, ndsm=n)
print('ok', y0.shape, y1.shape, float((y0 - y1).abs().mean()))

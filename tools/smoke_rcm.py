"""Identity and gradient checks for rectangular axial context."""
import torch

from geoseg.models.rectangular_context import RectangularContext


def main():
    torch.manual_seed(0)
    module = RectangularContext(8, kernel=5)
    feat = torch.randn(2, 8, 12, 16)
    delta = module(feat)
    if delta.shape != feat.shape:
        raise RuntimeError(f"shape {tuple(delta.shape)}")
    if float(delta.abs().max()) != 0:
        raise RuntimeError("zero projection changed the feature")
    torch.nn.init.normal_(module.proj.weight, std=0.02)
    module.zero_grad()
    frozen = torch.randn(2, 8, 12, 16, requires_grad=True)
    module(frozen.detach()).sum().backward()
    if frozen.grad is not None and float(frozen.grad.abs().sum()) != 0:
        raise RuntimeError("gradient entered the frozen feature")
    if module.horizontal.weight.grad is None or float(module.horizontal.weight.grad.abs().sum()) == 0:
        raise RuntimeError("horizontal strip received no gradient")
    if module.vertical.weight.grad is None or float(module.vertical.weight.grad.abs().sum()) == 0:
        raise RuntimeError("vertical strip received no gradient")
    print("RCM_SMOKE_PASS")


if __name__ == "__main__":
    main()

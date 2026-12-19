"""Identity and gradient checks for the large selective kernel."""
import torch

from geoseg.models.large_selective_kernel import LargeSelectiveKernel


def main():
    torch.manual_seed(0)
    module = LargeSelectiveKernel(16)
    feat = torch.randn(2, 16, 20, 24)
    delta = module(feat)
    if delta.shape != feat.shape:
        raise RuntimeError(f"shape {tuple(delta.shape)}")
    if float(delta.abs().max()) != 0:
        raise RuntimeError("zero projection changed the feature")

    torch.nn.init.normal_(module.proj.weight, std=0.02)
    module.zero_grad()
    frozen = torch.randn(2, 16, 20, 24, requires_grad=True)
    module(frozen.detach()).sum().backward()
    if frozen.grad is not None and float(frozen.grad.abs().sum()) != 0:
        raise RuntimeError("gradient entered the frozen feature")
    if module.dw1.weight.grad is None or float(module.dw1.weight.grad.abs().sum()) == 0:
        raise RuntimeError("near kernel received no gradient")
    if module.dw2.weight.grad is None or float(module.dw2.weight.grad.abs().sum()) == 0:
        raise RuntimeError("far kernel received no gradient")
    if module.select.weight.grad is None or float(module.select.weight.grad.abs().sum()) == 0:
        raise RuntimeError("spatial selection received no gradient")
    print("LSK_SMOKE_PASS")


if __name__ == "__main__":
    main()

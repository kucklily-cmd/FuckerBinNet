"""Identity and gradient checks for category-guided gathering."""
import torch

from geoseg.models.category_guided import CategoryGuidedGather


def main():
    torch.manual_seed(0)
    module = CategoryGuidedGather(8, 6, window=4)
    feat = torch.randn(2, 8, 10, 12, requires_grad=True)
    delta = module(feat)
    if delta.shape != feat.shape:
        raise RuntimeError(f"shape {tuple(delta.shape)}")
    if float(delta.abs().max()) != 0:
        raise RuntimeError("zero projections changed the feature")

    torch.nn.init.normal_(module.local_proj.weight, std=0.02)
    torch.nn.init.normal_(module.global_proj.weight, std=0.02)
    module.zero_grad()
    feat = torch.randn(2, 8, 10, 12, requires_grad=True)
    module(feat.detach()).sum().backward()
    if feat.grad is not None and float(feat.grad.abs().sum()) != 0:
        raise RuntimeError("gradient entered the frozen feature")
    if module.coarse.weight.grad is None or float(module.coarse.weight.grad.abs().sum()) == 0:
        raise RuntimeError("coarse class scores received no gradient")
    print("CIGG_SMOKE_PASS")


if __name__ == "__main__":
    main()

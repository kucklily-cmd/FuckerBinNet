"""Identity, resolution, and local-support checks for the full-resolution head."""
import torch
from torch import nn

from geoseg.models.fullres_decision import FullResDecision


def _identity_bn(module):
    for layer in module.modules():
        if isinstance(layer, nn.BatchNorm2d):
            nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)
            layer.running_mean.zero_()
            layer.running_var.fill_(1)


def main():
    torch.manual_seed(0)
    module = FullResDecision(4, 6, hidden=8)
    image = torch.randn(2, 3, 32, 40)
    feature = torch.randn(2, 4, 8, 10)
    delta = module(image, feature)
    if delta.shape != (2, 6, 32, 40):
        raise RuntimeError(f"unexpected shape {tuple(delta.shape)}")
    if float(delta.abs().max()) != 0:
        raise RuntimeError("zero-init classifier changed the logits")

    feature = feature.detach().requires_grad_(True)
    module.zero_grad()
    module(image, feature).sum().backward()
    if module.classifier.weight.grad is None or float(module.classifier.weight.grad.abs().sum()) == 0:
        raise RuntimeError("classifier received no gradient")
    first = module.mix[0][0].weight
    if first.grad is not None and float(first.grad.abs().sum()) != 0:
        raise RuntimeError("zero classifier leaked gradient into the stem at step 0")

    nn.init.normal_(module.classifier.weight, std=0.02)
    module.zero_grad()
    module(image, feature).sum().backward()
    if first.grad is None or float(first.grad.abs().sum()) == 0:
        raise RuntimeError("stem received no gradient after the classifier left zero")
    if feature.grad is None or float(feature.grad.abs().sum()) == 0:
        raise RuntimeError("condition feature received no gradient")

    local = FullResDecision(1, 1, hidden=1)
    local.eval()
    _identity_bn(local)
    convs = [layer[0] for layer in local.mix]
    with torch.no_grad():
        for conv in convs:
            conv.weight.zero_()
        convs[0].weight[0, 0, 1, 1] = 1
        convs[1].weight[0, 0, 1, 1] = 1
        convs[2].weight[0, 0, 1, 1] = 1
        local.classifier.weight.fill_(1)
        local.classifier.bias.zero_()
    impulse = torch.zeros(1, 3, 16, 16)
    impulse[0, 0, 8, 8] = 1
    out = local(impulse, torch.zeros(1, 1, 4, 4))
    peak = out[0, 0]
    if float(peak[8, 8]) <= 0 or int((peak.abs() > 1e-5).sum()) != 1:
        raise RuntimeError("impulse left the source pixel or was lost")

    with torch.no_grad():
        convs[0].weight.zero_()
        convs[0].weight[0, 0, 1, 2] = 1
    shifted = local(impulse, torch.zeros(1, 1, 4, 4))
    if float(shifted[0, 0, 8, 7]) <= 0 or int((shifted.abs() > 1e-5).sum()) != 1:
        raise RuntimeError("a one-pixel kernel did not move the decision by one pixel")
    print("FULLRES_SMOKE_PASS")


if __name__ == "__main__":
    main()

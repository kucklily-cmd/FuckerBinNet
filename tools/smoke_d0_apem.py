"""Verify APEM memory isolation and the fixed validation scoring rules."""
import io

import numpy as np
import torch

from geoseg.models.class_prototype_residual import ClassPrototypeResidual
from tools.eval_d0_apem import boundary_band, summarize


def main():
    torch.manual_seed(42)
    m = ClassPrototypeResidual(8, 6)
    feature = torch.randn(2, 8, 4, 4, requires_grad=True)
    logits = torch.randn(2, 6, 16, 16)
    target = torch.full((1, 16, 16), 6, dtype=torch.long)
    assert torch.equal(m(feature, logits), logits)
    m.update(feature[:1], target)
    assert not m.updates.any()

    target[:, :, :8] = 4
    before_update = m(feature, logits)
    before_update.sum().backward()
    m.update(feature[:1], target)
    assert m.updates.tolist() == [0, 0, 0, 0, 1]
    assert torch.equal(m(feature, logits), logits)
    m.zero_grad()
    m(feature, logits)[:, 4].square().sum().backward()
    assert m.scale.grad.abs() > 0
    with torch.no_grad():
        m.scale.fill_(0.5)
        expected = m(feature, logits)
    assert torch.equal(expected[:, [0, 1, 2, 3, 5]], logits[:, [0, 1, 2, 3, 5]])
    assert not torch.equal(expected[:, 4], logits[:, 4])
    m.eval().update(feature[:1], torch.zeros_like(target))
    assert m.updates.tolist() == [0, 0, 0, 0, 1]
    assert torch.equal(m(feature, logits), expected)

    store = io.BytesIO()
    torch.save(m.state_dict(), store)
    store.seek(0)
    restored = ClassPrototypeResidual(8, 6).eval()
    restored.load_state_dict(torch.load(store, weights_only=True))
    assert torch.equal(restored(feature, logits), expected)
    assert torch.equal(m.updates, restored.updates)

    target = np.tile(np.array([0] * 10 + [1] * 10 + [6] * 5), (10, 1))
    band = boundary_band(target, target < 6, radius=2)
    assert band[:, 7:13].all() and band.sum() == 60
    assert not boundary_band(target, target == 0).any()
    confusion = np.diag([10, 20, 30, 40, 50, 0])
    confusion[0, 5] = 5
    report = summarize(confusion, ["a", "b", "c", "d", "e", "ignore_as_prediction"])
    assert np.isclose(report["miou5"], (10 / 15 + 4) / 5)
    print("APEM and validation diagnostics smoke passed")


if __name__ == "__main__":
    main()

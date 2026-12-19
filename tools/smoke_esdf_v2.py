"""Fast unit smoke for ESDF-V2; does not require the full Swin/Mamba model."""
import os
import sys

import torch

sys.path.insert(0, os.getcwd())

from geoseg.models.esdf import (  # noqa: E402
    ESDFR,
    LearnableSoftBandDecomposition,
    SharedDualBandRouter,
)


def main():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(2, 32, 24, 24, device=device)

    fdu = LearnableSoftBandDecomposition().to(device)
    bands = fdu(x)
    reconstruction_error = (sum(bands) - x).abs().max().item()
    assert reconstruction_error < 2e-5, reconstruction_error

    router = SharedDualBandRouter(32).to(device)
    _, _, alpha, beta = router(x, bands)
    uniform_error = max(
        (alpha - 1.0 / 3.0).abs().max().item(),
        (beta - 1.0 / 3.0).abs().max().item(),
    )
    assert uniform_error < 1e-6, uniform_error

    variants = [
        dict(use_fdu=False, use_dar=False, use_env=False, use_sgb=False),
        dict(use_fdu=True, use_dar=False, use_env=False, use_sgb=False),
        dict(use_fdu=True, use_dar=True, use_env=False, use_sgb=False),
        dict(use_fdu=True, use_dar=True, use_env=True, use_sgb=True),
    ]
    for switches in variants:
        block = ESDFR(32, **switches).to(device)
        out, aux = block(x)
        identity_error = (out - x).abs().max().item()
        assert identity_error == 0.0, (switches, identity_error)
        assert out.shape == x.shape
        assert aux["F_s"].shape == x.shape

    # Zero injection is intentionally a one-step warm-up: step 1 trains the
    # injection, step 2 propagates segmentation gradients into the adapter.
    block = ESDFR(32, use_fdu=True, use_dar=True, use_env=True, use_sgb=True).to(device)
    optimizer = torch.optim.AdamW(block.parameters(), lr=1e-3)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        out, _ = block(x)
        loss = out.square().mean()
        loss.backward()
        optimizer.step()
    semantic_grad = sum(
        float(p.grad.abs().sum()) for p in block.semantic.parameters() if p.grad is not None
    )
    assert semantic_grad > 0.0, semantic_grad

    print(f"device={device}")
    print(f"fdu_reconstruction_max_error={reconstruction_error:.3e}")
    print(f"router_uniform_max_error={uniform_error:.3e}")
    print(f"semantic_grad_after_two_steps={semantic_grad:.3e}")
    print("ESDF_V2_SMOKE_PASS")


if __name__ == "__main__":
    main()

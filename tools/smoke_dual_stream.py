"""Smoke test for the environment-boundary dual-stream decoder (D0-D3)."""
import sys
from types import SimpleNamespace

import torch

from geoseg.losses.esdf_v5_loss import (
    esdf_v5_pair_loss,
    make_environment_intervention,
    supervised_bcm_edge_loss,
)
from geoseg.models.PyramidMamba import PyramidMamba

STAGES = {
    "d0": dict(use_hwde_bypass=False, use_bcm=False, use_esdf=False),
    "d1": dict(use_hwde_bypass=True, use_bcm=False, use_esdf=False),
    "d2": dict(use_hwde_bypass=True, use_bcm=True, use_esdf=False),
    "d3": dict(use_hwde_bypass=True, use_bcm=True, use_esdf=True),
}


def build(flags, size):
    return PyramidMamba(
        pretrained=False, num_classes=6, decoder_channels=128, last_feat_size=size // 32,
        img_size=size, use_region_boundary_graph=True, graph_at_mid_level=True,
        graph_pool_size=16, graph_init_scale=0.001, use_mid_bgs=True,
        use_dual_stream=True, esdf_version="v4", esdf_stage="canonical", **flags,
    ).cuda()


def main():
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    torch.manual_seed(0)
    cfg = SimpleNamespace(
        ignore_index=6, v5_feature_consistency_weight=0.05, v5_car_consistency_weight=1.0,
        v6_bcm_edge_weight=0.10, dual_sem_aux_weight=0.4,
        dual_v4r_env_weight=0.10, dual_v4r_dis_weight=0.01,
    )
    for name, flags in STAGES.items():
        net = build(flags, size)
        net.train()
        img = torch.randn(1, 3, size, size, device="cuda")
        mask = torch.randint(0, 6, (1, size, size), device="cuda")
        img_aug, inter = make_environment_intervention(img, mask=mask)
        logits = net(torch.cat([img, img_aug], 0))
        assert logits.shape == (2, 6, size, size), logits.shape
        pred, pred_aug = logits.chunk(2, 0)
        loss = 0.5 * torch.nn.functional.cross_entropy(pred, mask) \
            + 0.5 * torch.nn.functional.cross_entropy(pred_aug, mask)
        aux = esdf_v5_pair_loss(net, pred, pred_aug, mask, inter, cfg)
        (loss + aux).backward()
        stats = getattr(net, "last_esdf_losses", {})
        dec = net.decoder
        assert dec.last_sem_aux_logits is not None
        if flags["use_hwde_bypass"]:
            g = dec.hwde_bypass.out_proj.weight.grad
            assert g is not None and g.abs().sum() > 0, "HWDE out_proj has no gradient"
        if flags["use_bcm"]:
            assert "v6_bcm_edge" in stats, stats
            net.zero_grad(set_to_none=True)
            net(torch.cat([img, img_aug], 0))
            supervised_bcm_edge_loss(dec.last_bcm_edge_logits, mask).backward()
            leak = [p.grad for p in dec.deep_to_mid.parameters() if p.grad is not None]
            assert all(t.abs().sum() == 0 for t in leak), "edge loss leaked into semantic stream"
        if flags["use_esdf"]:
            assert "dual_v4r_rec" in stats and "v5_feat" in stats, stats
        net.eval()
        with torch.no_grad():
            out = net(img)
        assert out.shape == (1, 6, size, size)
        n_new = sum(p.numel() for n, p in net.named_parameters()
                    if any(k in n for k in ("boundary_down", "boundary_to_shallow", "dual_gate", "sem_aux_head")))
        print(f"{name}: ok  stats={ {k: round(v, 4) for k, v in stats.items()} }  dual_params={n_new}  "
              f"mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GB")
        del net
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    print("DUAL_STREAM_SMOKE_PASS")


if __name__ == "__main__":
    main()

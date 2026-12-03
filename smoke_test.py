import argparse
import glob
import os

import torch
import yaml

from dynmamba.models.builder import build_discriminator, build_generator
from dynmamba.models.losses import DynMambaLoss, GANLoss3D
from dynmamba.utils.seed import seed_everything


def main():
    parser = argparse.ArgumentParser(description="Smoke test all 5 DynMamba-GAN-3D ablation configs")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--small", action="store_true", help="Use smaller patch (32x64x64) for fast smoke test")
    args = parser.parse_args()

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda")
    shape = (1, 1, 32, 64, 64) if args.small else (1, 1, 32, 128, 128)
    config_paths = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "configs", "ablation_*.yaml")))
    assert len(config_paths) == 5, f"Expected 5 ablation configs, found {len(config_paths)}"

    print(f"Running smoke test on device={device}, input_shape={shape}")

    for cfg_path in config_paths:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        seed = int(cfg.get("seed", 42))
        seed_everything(seed, deterministic=True)

        net_g = build_generator(cfg, allow_fallback=True).to(device)
        net_d = build_discriminator(cfg)
        if net_d is not None:
            net_d = net_d.to(device)

        x = torch.randn(shape, device=device)
        gt = torch.randn((shape[0], 3, *shape[2:]), device=device).clamp(-1.0, 1.0)
        roi = (torch.rand(shape, device=device) > 0.5).float()

        pred = net_g(x)
        assert pred.shape == gt.shape, f"Shape mismatch: {pred.shape} vs {gt.shape}"

        lcfg = cfg["loss"]
        crit_g = DynMambaLoss(
            lambda_adv=float(lcfg["lambda_adv"]),
            lambda_pix=float(lcfg["lambda_pix"]),
            lambda_dyn=float(lcfg["lambda_dyn"]),
            gan_mode=str(lcfg["gan_mode"]),
        )
        disc_fake = net_d(x, pred) if net_d is not None else None
        loss_g, stats = crit_g(pred, gt, x, disc_pred_fake=disc_fake, use_adv=(net_d is not None), roi_mask=roi)
        loss_g.backward()

        if net_d is not None:
            crit_d = GANLoss3D(gan_mode=str(lcfg["gan_mode"]))
            d_loss = 0.5 * (crit_d(net_d(x, gt), True) + crit_d(net_d(x, pred.detach()), False))
            d_loss.backward()

        n_g = sum(p.numel() for p in net_g.parameters())
        n_d = sum(p.numel() for p in net_d.parameters()) if net_d is not None else 0
        print(
            f"[PASS] {os.path.basename(cfg_path):35s} | G={n_g/1e6:.3f}M | D={n_d/1e6:.3f}M | "
            f"g_total={stats['g_total']:.3f} | g_dyn={stats['g_dyn']:.3f}"
        )

    # Determinism check across two identical runs with same seed
    with open(config_paths[3], "r", encoding="utf-8") as f:
        cfg_full = yaml.safe_load(f)
    outs = []
    for _ in range(2):
        seed_everything(42, deterministic=True)
        g = build_generator(cfg_full, allow_fallback=True).to(device)
        inp = torch.randn(shape, device=device)
        with torch.no_grad():
            outs.append(g(inp).cpu())
    max_diff = float((outs[0] - outs[1]).abs().max().item())
    assert max_diff == 0.0, f"Seed determinism failed: max_diff={max_diff}"
    print(f"[PASS] Seed determinism verified (max_diff={max_diff})")


if __name__ == "__main__":
    main()

import argparse
import glob
import os

import torch
import yaml

from dynmamba.models.builder import build_discriminator, build_generator
from dynmamba.models.losses import GANLoss3D, PhaseAwareLoss
from dynmamba.utils.seed import seed_everything


def main():
    parser = argparse.ArgumentParser(description="Smoke test all 6 baseline & unified configs")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--small", action="store_true", help="Use smaller patch (32x64x64) for fast smoke test")
    args = parser.parse_args()

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda")
    shape = (1, 1, 32, 64, 64) if args.small else (1, 1, 32, 128, 128)
    config_paths = sorted(
        glob.glob(os.path.join(os.path.dirname(__file__), "configs", "baseline_*.yaml"))
        + glob.glob(os.path.join(os.path.dirname(__file__), "configs", "unified_*.yaml"))
    )
    assert len(config_paths) == 6, f"Expected 6 configs, found {len(config_paths)}"

    print(f"Running smoke test on device={device}, input_shape={shape}")

    for cfg_path in config_paths:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        seed = int(cfg.get("seed", 42))
        seed_everything(seed, deterministic=True)

        use_phase_cond = bool(cfg["model"].get("use_phase_cond", False))
        net_g = build_generator(cfg, allow_fallback=True).to(device)
        net_d = build_discriminator(cfg)
        if net_d is not None:
            net_d = net_d.to(device)

        x = torch.randn(shape, device=device)
        gt = torch.randn(shape, device=device).clamp(-1.0, 1.0)
        roi = (torch.rand(shape, device=device) > 0.5).float()
        phase_id = torch.tensor([1], dtype=torch.long, device=device) if use_phase_cond else None

        pred = net_g(x, phase_id=phase_id) if use_phase_cond else net_g(x)
        assert pred.shape == gt.shape, f"Shape mismatch: {pred.shape} vs {gt.shape}"

        lcfg = cfg["loss"]
        dcfg = cfg["data"]
        lambda_sep = float(lcfg.get("lambda_sep", 0.0))
        sep_moment_mode = str(lcfg.get("sep_moment_mode", "ema")).lower()
        num_phases = int(cfg["model"].get("num_phases", 3))
        alt_phase_id = (phase_id + 1) % 3 if (use_phase_cond and lambda_sep > 0) else None
        pred_alt = net_g(x, phase_id=alt_phase_id) if alt_phase_id is not None else None

        crit_g = PhaseAwareLoss(
            lambda_adv=float(lcfg["lambda_adv"]),
            lambda_pix=float(lcfg["lambda_pix"]),
            lambda_grad=float(lcfg.get("lambda_grad", 0.0)),
            lambda_sparse=float(lcfg.get("lambda_sparse", 0.0)),
            lambda_sep=lambda_sep,
            sep_ema_momentum=float(lcfg.get("sep_ema_momentum", 0.05)),
            sep_moment_mode=sep_moment_mode,
            num_phases=num_phases,
            gan_mode=str(lcfg["gan_mode"]),
            roi_weight=float(lcfg.get("roi_weight", 1.0)),
            hu_window=tuple(float(v) for v in dcfg.get("hu_window", [-1000.0, 1000.0])),
            soft_hu_window=tuple(float(v) for v in lcfg.get("soft_hu_window", [-160.0, 240.0])),
        ).to(device)
        if net_d is not None:
            disc_fake = net_d(x, pred, phase_id=phase_id) if use_phase_cond else net_d(x, pred)
        else:
            disc_fake = None

        if alt_phase_id is not None:
            if sep_moment_mode == "precompute":
                mom_tbl = torch.stack(
                    [
                        PhaseAwareLoss.compute_sample_moment((gt * (0.5 + 0.25 * p) - x).abs()[0])
                        for p in range(num_phases)
                    ]
                )
                crit_g.set_phase_moments(mom_tbl)
            else:
                with torch.no_grad():
                    crit_g(pred.detach(), gt * 0.5, x, phase_id=alt_phase_id, use_adv=False, use_sep=False)

        loss_g, stats = crit_g(
            pred,
            gt,
            x,
            disc_pred_fake=disc_fake,
            pred_alt=pred_alt,
            phase_id=phase_id,
            alt_phase_id=alt_phase_id,
            use_adv=(net_d is not None),
            use_sep=(alt_phase_id is not None),
            roi_mask=roi,
        )
        loss_g.backward()

        if net_d is not None:
            crit_d = GANLoss3D(gan_mode=str(lcfg["gan_mode"]))
            pr = net_d(x, gt, phase_id=phase_id) if use_phase_cond else net_d(x, gt)
            pf = net_d(x, pred.detach(), phase_id=phase_id) if use_phase_cond else net_d(x, pred.detach())
            d_loss = 0.5 * (crit_d(pr, True) + crit_d(pf, False))
            d_loss.backward()

        n_g = sum(p.numel() for p in net_g.parameters())
        n_d = sum(p.numel() for p in net_d.parameters()) if net_d is not None else 0
        print(
            f"[PASS] {os.path.basename(cfg_path):32s} | cond={str(use_phase_cond):5s} | G={n_g/1e6:.3f}M | D={n_d/1e6:.3f}M | "
            f"g_total={stats['g_total']:.3f} | grad={stats['g_grad']:.4f} | sp={stats['g_sparse']:.4f} | "
            f"sep={stats['g_sep']:.4f} (m={stats['g_m_auto']:.3f})"
        )

    with open(config_paths[-1], "r", encoding="utf-8") as f:
        cfg_full = yaml.safe_load(f)
    outs = []
    for _ in range(2):
        seed_everything(42, deterministic=True)
        g = build_generator(cfg_full, allow_fallback=True).to(device)
        inp = torch.randn(shape, device=device)
        p = torch.tensor([0], dtype=torch.long, device=device)
        with torch.no_grad():
            outs.append(g(inp, phase_id=p).cpu())
    max_diff = float((outs[0] - outs[1]).abs().max().item())
    assert max_diff == 0.0, f"Seed determinism failed: max_diff={max_diff}"
    print(f"[PASS] Seed determinism verified (max_diff={max_diff})")


if __name__ == "__main__":
    main()

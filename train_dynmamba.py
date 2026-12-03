import argparse
import csv
import json
import os
import time
from typing import Dict, List

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from dynmamba.data.mct_dataset import (
    MCTPatchDataset,
    MCTVolumeDataset,
    discover_and_split_patients,
    norm_to_hu,
)
from dynmamba.models.builder import build_discriminator, build_generator, sliding_window_infer_3d
from dynmamba.models.losses import DynMambaLoss, GANLoss3D
from dynmamba.utils.seed import make_torch_generator, make_worker_init_fn, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Train 3D DynMamba-GAN on MCT-LTDiag")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--data_root", type=str, required=True, help="Root directory of MCT-LTDiag")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save checkpoints & logs")
    parser.add_argument("--max_patients", type=int, default=None, help="Override max_patients (train+val+test)")
    parser.add_argument("--seed", type=int, default=None, help="Override global seed")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch_size")
    parser.add_argument("--allow_fallback", action="store_true", help="Allow CPU/no-mamba_ssm fallback for debugging")
    return parser.parse_args()


def load_config(args) -> Dict:
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.max_patients is not None:
        cfg["data"]["max_patients"] = int(args.max_patients)
    if args.epochs is not None:
        cfg["train"]["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = int(args.batch_size)
    return cfg


def make_poly_lambda(total_steps: int, power: float = 0.9):
    total_steps = max(1, int(total_steps))

    def _fn(step: int) -> float:
        progress = min(1.0, max(0.0, float(step) / float(total_steps)))
        return max(1e-6, (1.0 - progress) ** power)

    return _fn


@torch.no_grad()
def evaluate_val(
    net_g: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    patch_size,
    hu_window,
    use_amp: bool,
) -> Dict[str, float]:
    net_g.eval()
    hu_min, hu_max = float(hu_window[0]), float(hu_window[1])
    hu_range = hu_max - hu_min
    maes = [[], [], []]
    psnrs = [[], [], []]

    for batch in val_loader:
        ncct = batch["ncct"].to(device, non_blocking=True)
        cect = batch["cect"].to(device, non_blocking=True)
        pred = sliding_window_infer_3d(net_g, ncct, patch_size=patch_size, overlap=(8, 32, 32), use_amp=use_amp)

        pred_hu = norm_to_hu(pred.cpu().numpy()[0], hu_min, hu_max)
        gt_hu = norm_to_hu(cect.cpu().numpy()[0], hu_min, hu_max)
        for p_idx in range(3):
            diff = pred_hu[p_idx] - gt_hu[p_idx]
            mae = float(np.mean(np.abs(diff)))
            mse = float(np.mean(diff ** 2))
            psnr = float(20.0 * np.log10(hu_range / np.sqrt(max(mse, 1e-8))))
            maes[p_idx].append(mae)
            psnrs[p_idx].append(psnr)

    names = ["ap", "pvp", "dp"]
    metrics: Dict[str, float] = {}
    for i, n in enumerate(names):
        metrics[f"val_mae_{n}"] = float(np.mean(maes[i]))
        metrics[f"val_psnr_{n}"] = float(np.mean(psnrs[i]))
    metrics["val_mae_mean"] = float(np.mean([metrics[f"val_mae_{n}"] for n in names]))
    metrics["val_psnr_mean"] = float(np.mean([metrics[f"val_psnr_{n}"] for n in names]))
    return metrics


def main():
    args = parse_args()
    cfg = load_config(args)
    seed = int(cfg.get("seed", 42))
    seed_everything(seed, deterministic=True)

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "resolved_config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    dcfg = cfg["data"]
    tcfg = cfg["train"]
    lcfg = cfg["loss"]

    split_path = os.path.join(args.output_dir, f"split_seed{seed}_n{dcfg.get('max_patients', 'all')}.json")
    splits = discover_and_split_patients(
        data_root=args.data_root,
        max_patients=dcfg.get("max_patients"),
        train_ratio=float(dcfg.get("train_ratio", 0.70)),
        val_ratio=float(dcfg.get("val_ratio", 0.15)),
        seed=seed,
        save_split_path=split_path,
    )

    patch_size = tuple(int(x) for x in dcfg.get("patch_size", [32, 128, 128]))
    hu_window = tuple(float(x) for x in dcfg.get("hu_window", [-160.0, 240.0]))

    train_ds = MCTPatchDataset(
        splits["train"],
        patch_size=patch_size,
        patches_per_volume=int(dcfg.get("patches_per_volume", 4)),
        hu_window=hu_window,
        fg_sample_prob=float(dcfg.get("fg_sample_prob", 0.70)),
        augment=True,
        seed=seed,
    )
    val_ds = MCTVolumeDataset(splits["val"], hu_window=hu_window)

    train_loader = DataLoader(
        train_ds,
        batch_size=int(tcfg.get("batch_size", 2)),
        shuffle=True,
        num_workers=int(dcfg.get("num_workers", 2)),
        pin_memory=True,
        worker_init_fn=make_worker_init_fn(seed),
        generator=make_torch_generator(seed),
        drop_last=True,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net_g = build_generator(cfg, allow_fallback=args.allow_fallback).to(device)
    net_d = build_discriminator(cfg)
    if net_d is not None:
        net_d = net_d.to(device)

    n_params_g = sum(p.numel() for p in net_g.parameters())
    n_params_d = sum(p.numel() for p in net_d.parameters()) if net_d is not None else 0
    print(f"[{cfg['experiment_name']}] G params: {n_params_g:,} ({n_params_g/1e6:.3f}M) | D params: {n_params_d:,}")

    criterion_g = DynMambaLoss(
        lambda_adv=float(lcfg.get("lambda_adv", 1.0)),
        lambda_pix=float(lcfg.get("lambda_pix", 100.0)),
        lambda_dyn=float(lcfg.get("lambda_dyn", 30.0)),
        gan_mode=str(lcfg.get("gan_mode", "lsgan")),
        roi_weight=float(lcfg.get("roi_weight", 1.0)),
    )
    criterion_d = GANLoss3D(gan_mode=str(lcfg.get("gan_mode", "lsgan")))

    epochs = int(tcfg.get("epochs", 20))
    grad_accum = max(1, int(tcfg.get("grad_accum_steps", 4)))
    poly_power = float(tcfg.get("poly_power", 0.9))
    warmup_epochs = int(tcfg.get("gan_warmup_epochs", 2))
    grad_clip = float(tcfg.get("grad_clip_norm", 5.0))
    use_amp = bool(tcfg.get("amp", True)) and (device.type == "cuda")

    opt_g = torch.optim.Adam(
        net_g.parameters(),
        lr=float(tcfg.get("lr_g", 2e-4)),
        betas=(float(tcfg.get("beta1", 0.5)), float(tcfg.get("beta2", 0.999))),
    )
    steps_per_epoch = max(1, len(train_loader) // grad_accum)
    total_opt_steps = max(1, epochs * steps_per_epoch)
    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, lr_lambda=make_poly_lambda(total_opt_steps, poly_power))
    scaler_g = torch.amp.GradScaler("cuda", enabled=use_amp)

    if net_d is not None:
        opt_d = torch.optim.Adam(
            net_d.parameters(),
            lr=float(tcfg.get("lr_d", 1e-4)),
            betas=(float(tcfg.get("beta1", 0.5)), float(tcfg.get("beta2", 0.999))),
        )
        sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, lr_lambda=make_poly_lambda(total_opt_steps, poly_power))
        scaler_d = torch.amp.GradScaler("cuda", enabled=use_amp)
    else:
        opt_d = sched_d = scaler_d = None

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_mae = float("inf")
    history: List[Dict[str, float]] = []
    epoch_times: List[float] = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        net_g.train()
        if net_d is not None:
            net_d.train()

        use_adv_now = (net_d is not None) and (epoch > warmup_epochs)
        epoch_logs: Dict[str, List[float]] = {"g_total": [], "g_pix": [], "g_dyn": [], "g_adv": [], "d_loss": []}

        opt_g.zero_grad(set_to_none=True)
        if opt_d is not None:
            opt_d.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader, start=1):
            ncct = batch["ncct"].to(device, non_blocking=True)
            cect = batch["cect"].to(device, non_blocking=True)
            roi_mask = batch["roi_mask"].to(device, non_blocking=True)

            # 1) Generator step
            if net_d is not None:
                for p in net_d.parameters():
                    p.requires_grad_(False)

            with torch.amp.autocast("cuda", enabled=use_amp):
                pred_3p = net_g(ncct)
                disc_fake = net_d(ncct, pred_3p) if use_adv_now else None
                loss_g, g_stats = criterion_g(
                    pred_3p=pred_3p,
                    target_3p=cect,
                    ncct=ncct,
                    disc_pred_fake=disc_fake,
                    use_adv=use_adv_now,
                    roi_mask=roi_mask,
                )
                loss_g_scaled = loss_g / grad_accum

            scaler_g.scale(loss_g_scaled).backward()

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                if grad_clip > 0:
                    scaler_g.unscale_(opt_g)
                    torch.nn.utils.clip_grad_norm_(net_g.parameters(), grad_clip)
                scaler_g.step(opt_g)
                scaler_g.update()
                opt_g.zero_grad(set_to_none=True)
                sched_g.step()

            for k in ("g_total", "g_pix", "g_dyn", "g_adv"):
                epoch_logs[k].append(g_stats[k])

            # 2) Discriminator step (after warmup)
            if use_adv_now and net_d is not None and opt_d is not None and scaler_d is not None:
                for p in net_d.parameters():
                    p.requires_grad_(True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred_real = net_d(ncct, cect)
                    pred_fake = net_d(ncct, pred_3p.detach())
                    loss_d = 0.5 * (
                        criterion_d(pred_real, target_is_real=True)
                        + criterion_d(pred_fake, target_is_real=False)
                    )
                    loss_d_scaled = loss_d / grad_accum
                scaler_d.scale(loss_d_scaled).backward()

                if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                    if grad_clip > 0:
                        scaler_d.unscale_(opt_d)
                        torch.nn.utils.clip_grad_norm_(net_d.parameters(), grad_clip)
                    scaler_d.step(opt_d)
                    scaler_d.update()
                    opt_d.zero_grad(set_to_none=True)
                    sched_d.step()

                epoch_logs["d_loss"].append(float(loss_d.detach().item()))
            else:
                epoch_logs["d_loss"].append(0.0)

        val_metrics = evaluate_val(net_g, val_loader, device, patch_size, hu_window, use_amp)
        dt = time.time() - t0
        epoch_times.append(dt)

        row = {
            "epoch": epoch,
            "lr_g": float(opt_g.param_groups[0]["lr"]),
            "train_g_total": float(np.mean(epoch_logs["g_total"])),
            "train_g_pix": float(np.mean(epoch_logs["g_pix"])),
            "train_g_dyn": float(np.mean(epoch_logs["g_dyn"])),
            "train_g_adv": float(np.mean(epoch_logs["g_adv"])),
            "train_d_loss": float(np.mean(epoch_logs["d_loss"])),
            **val_metrics,
            "epoch_sec": dt,
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{epochs} | G={row['train_g_total']:.2f} "
            f"(pix={row['train_g_pix']:.4f}, dyn={row['train_g_dyn']:.4f}) | "
            f"Val MAE={row['val_mae_mean']:.2f} HU | Val PSNR={row['val_psnr_mean']:.2f} dB | {dt:.1f}s"
        )

        ckpt = {
            "epoch": epoch,
            "config": cfg,
            "net_g": net_g.state_dict(),
            "net_d": net_d.state_dict() if net_d is not None else None,
            "val_metrics": val_metrics,
        }
        torch.save(ckpt, os.path.join(args.output_dir, "last.pt"))
        if val_metrics["val_mae_mean"] < best_val_mae:
            best_val_mae = val_metrics["val_mae_mean"]
            torch.save(ckpt, os.path.join(args.output_dir, "best.pt"))

    # Save history CSV & run summary JSON
    hist_path = os.path.join(args.output_dir, "history.csv")
    with open(hist_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
    )
    summary = {
        "experiment_name": cfg["experiment_name"],
        "seed": seed,
        "params_g": n_params_g,
        "params_g_m": round(n_params_g / 1e6, 4),
        "params_d": n_params_d,
        "best_val_mae_hu": best_val_mae,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "avg_epoch_sec": round(float(np.mean(epoch_times)), 2),
        "train_patients": len(splits["train"]),
        "val_patients": len(splits["val"]),
        "test_patients": len(splits["test"]),
    }
    with open(os.path.join(args.output_dir, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Training complete. Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

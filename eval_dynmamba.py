import argparse
import csv
import json
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from dynmamba.data.mct_dataset import MCTVolumeDataset, discover_and_split_patients, norm_to_hu
from dynmamba.models.builder import build_generator, sliding_window_infer_3d
from dynmamba.utils.seed import seed_everything


def compute_ssim_3d_slicewise(pred_hu: np.ndarray, gt_hu: np.ndarray, data_range: float) -> float:
    """Compute mean 2D SSIM across axial slices using pure numpy/scipy or skimage if available."""
    try:
        from skimage.metrics import structural_similarity as ssim

        vals = [ssim(gt_hu[z], pred_hu[z], data_range=data_range) for z in range(gt_hu.shape[0])]
        return float(np.mean(vals))
    except ImportError:
        c1 = (0.01 * data_range) ** 2
        c2 = (0.03 * data_range) ** 2
        mu_x = np.mean(pred_hu, axis=(1, 2), keepdims=True)
        mu_y = np.mean(gt_hu, axis=(1, 2), keepdims=True)
        sx = np.var(pred_hu, axis=(1, 2), keepdims=True)
        sy = np.var(gt_hu, axis=(1, 2), keepdims=True)
        sxy = np.mean((pred_hu - mu_x) * (gt_hu - mu_y), axis=(1, 2), keepdims=True)
        num = (2 * mu_x * mu_y + c1) * (2 * sxy + c2)
        den = (mu_x ** 2 + mu_y ** 2 + c1) * (sx + sy + c2)
        return float(np.mean(num / np.maximum(den, 1e-8)))


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate 3D DynMamba-GAN on MCT-LTDiag test split")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best.pt or last.pt")
    parser.add_argument("--data_root", type=str, required=True, help="Root directory of MCT-LTDiag")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to write eval CSV/JSON")
    parser.add_argument("--max_patients", type=int, default=None, help="Override max_patients")
    parser.add_argument("--seed", type=int, default=None, help="Override seed")
    parser.add_argument("--allow_fallback", action="store_true", help="Allow fallback SSM when mamba_ssm missing")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.max_patients is not None:
        cfg["data"]["max_patients"] = int(args.max_patients)

    seed = int(cfg.get("seed", 42))
    seed_everything(seed, deterministic=True)
    os.makedirs(args.output_dir, exist_ok=True)

    dcfg = cfg["data"]
    splits = discover_and_split_patients(
        data_root=args.data_root,
        max_patients=dcfg.get("max_patients"),
        train_ratio=float(dcfg.get("train_ratio", 0.70)),
        val_ratio=float(dcfg.get("val_ratio", 0.15)),
        seed=seed,
    )
    hu_window = tuple(float(x) for x in dcfg.get("hu_window", [-160.0, 240.0]))
    hu_min, hu_max = hu_window
    hu_range = hu_max - hu_min
    patch_size = tuple(int(x) for x in dcfg.get("patch_size", [32, 128, 128]))

    test_ds = MCTVolumeDataset(splits["test"], hu_window=hu_window)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net_g = build_generator(cfg, allow_fallback=args.allow_fallback).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    net_g.load_state_dict(ckpt["net_g"])
    net_g.eval()

    use_amp = bool(cfg["train"].get("amp", True)) and (device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    per_case_rows: List[Dict[str, object]] = []
    phase_names = ["AP", "PVP", "DP"]

    for batch in test_loader:
        pid = batch["patient_id"][0]
        subtype = batch["subtype"][0]
        ncct = batch["ncct"].to(device)
        cect = batch["cect"].to(device)
        liver_mask: Optional[np.ndarray] = batch["liver_mask"].numpy()[0, 0] > 0 if "liver_mask" in batch else None
        tumor_mask: Optional[np.ndarray] = batch["tumor_mask"].numpy()[0, 0] > 0 if "tumor_mask" in batch else None

        t0 = time.time()
        pred = sliding_window_infer_3d(net_g, ncct, patch_size=patch_size, overlap=(8, 32, 32), use_amp=use_amp)
        infer_sec = time.time() - t0

        ncct_hu = norm_to_hu(ncct.cpu().numpy()[0, 0], hu_min, hu_max)
        pred_hu = norm_to_hu(pred.cpu().numpy()[0], hu_min, hu_max)
        gt_hu = norm_to_hu(cect.cpu().numpy()[0], hu_min, hu_max)

        row: Dict[str, object] = {"patient_id": pid, "subtype": subtype, "infer_sec": round(infer_sec, 3)}
        if tumor_mask is not None and np.any(tumor_mask):
            row["tac_gt_NC"] = float(np.mean(ncct_hu[tumor_mask]))
            row["tac_pred_NC"] = float(np.mean(ncct_hu[tumor_mask]))

        for idx, pname in enumerate(phase_names):
            diff = pred_hu[idx] - gt_hu[idx]
            mae = float(np.mean(np.abs(diff)))
            rmse = float(np.sqrt(np.mean(diff ** 2)))
            psnr = float(20.0 * np.log10(hu_range / max(rmse, 1e-8)))
            ssim = compute_ssim_3d_slicewise(pred_hu[idx], gt_hu[idx], data_range=hu_range)
            row[f"MAE_{pname}"] = mae
            row[f"RMSE_{pname}"] = rmse
            row[f"PSNR_{pname}"] = psnr
            row[f"SSIM_{pname}"] = ssim

            if liver_mask is not None and np.any(liver_mask):
                row[f"Liver_MAE_{pname}"] = float(np.mean(np.abs(diff[liver_mask])))
            if tumor_mask is not None and np.any(tumor_mask):
                row[f"Tumor_MAE_{pname}"] = float(np.mean(np.abs(diff[tumor_mask])))
                row[f"tac_gt_{pname}"] = float(np.mean(gt_hu[idx][tumor_mask]))
                row[f"tac_pred_{pname}"] = float(np.mean(pred_hu[idx][tumor_mask]))

        per_case_rows.append(row)

    csv_path = os.path.join(args.output_dir, "test_per_case.csv")
    if per_case_rows:
        fieldnames = list(per_case_rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(per_case_rows)

    numeric_keys = [k for k in per_case_rows[0].keys() if k not in ("patient_id", "subtype")] if per_case_rows else []
    summary = {
        "experiment_name": cfg["experiment_name"],
        "num_test_cases": len(per_case_rows),
        "peak_vram_gb": round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)), 3)
        if device.type == "cuda"
        else 0.0,
        "mean_metrics": {k: round(float(np.mean([float(r[k]) for r in per_case_rows if k in r])), 4) for k in numeric_keys},
    }
    with open(os.path.join(args.output_dir, "eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Evaluation Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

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
from dynmamba.utils.metrics_q1 import (
    SOFT_WINDOW_HU,
    build_clean_body_mask,
    evaluate_dual_window_metrics,
    evaluate_window_metrics,
)
from dynmamba.utils.seed import seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate 3D DynMamba-GAN on MCT-LTDiag test split (Q1 Dual-Window Standard)")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best.pt or last.pt")
    parser.add_argument("--data_root", type=str, required=True, help="Root directory of MCT-LTDiag")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to write eval CSV/JSON")
    parser.add_argument("--max_patients", type=int, default=None, help="Max patients in TRAIN split (val & test kept intact)")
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
    hu_window = tuple(float(x) for x in dcfg.get("hu_window", [-1000.0, 1000.0]))
    hu_min, hu_max = hu_window
    patch_size = tuple(int(x) for x in dcfg.get("patch_size", [32, 128, 128]))

    test_ds = MCTVolumeDataset(
        splits["test"],
        hu_window=hu_window,
        input_is_normalized=bool(dcfg.get("input_is_normalized", True)),
    )
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net_g = build_generator(cfg, allow_fallback=args.allow_fallback).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    net_g.load_state_dict(ckpt["net_g"])
    net_g.eval()
    n_params_g = sum(p.numel() for p in net_g.parameters())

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
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_sec = time.time() - t0

        ncct_hu = norm_to_hu(ncct.cpu().numpy()[0, 0], hu_min, hu_max)
        pred_hu = norm_to_hu(pred.cpu().numpy()[0], hu_min, hu_max)
        gt_hu = norm_to_hu(cect.cpu().numpy()[0], hu_min, hu_max)

        row: Dict[str, object] = {"patient_id": pid, "subtype": subtype, "infer_sec": round(infer_sec, 4)}
        if tumor_mask is not None and np.any(tumor_mask):
            row["tac_gt_NC"] = float(np.mean(ncct_hu[tumor_mask]))
            row["tac_pred_NC"] = float(np.mean(ncct_hu[tumor_mask]))

        for idx, pname in enumerate(phase_names):
            # Clean Body Mask Omega_B from ground truth
            body_mask = build_clean_body_mask(gt_hu[idx])
            dw = evaluate_dual_window_metrics(pred_hu[idx], gt_hu[idx], body_mask)
            for mk, mv in dw.items():
                row[f"{pname}_{mk}"] = mv

            # Tier 4A/4B ROI metrics inside Soft-Tissue Window [-200, 300] HU
            if liver_mask is not None and np.any(liver_mask):
                lm = evaluate_window_metrics(pred_hu[idx], gt_hu[idx], liver_mask, *SOFT_WINDOW_HU)
                row[f"{pname}_liver_mae"] = lm["mae"]
                row[f"{pname}_liver_psnr"] = lm["psnr"]
                row[f"{pname}_liver_ssim"] = lm["ssim"]
            if tumor_mask is not None and np.any(tumor_mask):
                tm = evaluate_window_metrics(pred_hu[idx], gt_hu[idx], tumor_mask, *SOFT_WINDOW_HU)
                row[f"{pname}_tumor_mae"] = tm["mae"]
                row[f"{pname}_tumor_psnr"] = tm["psnr"]
                row[f"{pname}_tumor_ssim"] = tm["ssim"]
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
    mean_metrics: Dict[str, float] = {}
    std_metrics: Dict[str, float] = {}
    for k in numeric_keys:
        vals = [float(r[k]) for r in per_case_rows if k in r and not np.isnan(float(r[k]))]
        if vals:
            mean_metrics[k] = round(float(np.mean(vals)), 4)
            std_metrics[k] = round(float(np.std(vals)), 4)

    summary = {
        "experiment_name": cfg["experiment_name"],
        "params_g": n_params_g,
        "params_g_m": round(n_params_g / 1e6, 4),
        "num_test_cases": len(per_case_rows),
        "peak_vram_gb": round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)), 3)
        if device.type == "cuda"
        else 0.0,
        "mean_metrics": mean_metrics,
        "std_metrics": std_metrics,
    }
    with open(os.path.join(args.output_dir, "eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Evaluation Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

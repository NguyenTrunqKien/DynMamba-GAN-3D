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

from dynmamba.data.mct_dataset import MCTPhaseVolumeDataset, discover_and_split_patients, norm_to_hu
from dynmamba.models.builder import build_generator, sliding_window_infer_3d
from dynmamba.utils.metrics_q1 import (
    SOFT_WINDOW_HU,
    build_clean_body_mask,
    compute_lpips_volume,
    evaluate_dual_window_metrics,
    evaluate_totalseg_dice,
    evaluate_window_metrics,
)
from dynmamba.utils.seed import seed_everything


def _load_affine(nifti_path: str) -> np.ndarray:
    try:
        import nibabel as nib

        return nib.load(nifti_path).affine
    except Exception:
        return np.eye(4, dtype=np.float32)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate 3D DynMamba-GAN / Baselines on MCT-LTDiag test split")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best.pt or last.pt")
    parser.add_argument("--data_root", type=str, required=True, help="Root directory of MCT-LTDiag")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to write eval CSV/JSON")
    parser.add_argument("--phase", type=str, default=None, help="Phase mode: ap | pvp | dp (single) or all (unified)")
    parser.add_argument("--max_patients", type=int, default=None, help="Max patients in TRAIN split (val & test kept intact)")
    parser.add_argument("--seed", type=int, default=None, help="Override seed")
    parser.add_argument("--no_lpips", action="store_true", help="Disable LPIPS evaluation")
    parser.add_argument("--eval_dice", action="store_true", help="Enable TotalSegmentator downstream DICE evaluation")
    parser.add_argument("--gt_seg_cache_dir", type=str, default=None, help="Shared cache dir for GT TotalSegmentator masks")
    parser.add_argument("--save_nifti", action="store_true", help="Save synthesized 3D NIfTI volumes per phase")
    parser.add_argument("--allow_fallback", action="store_true", help="Allow fallback SSM when mamba_ssm missing")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.phase is not None:
        cfg["data"]["phase"] = str(args.phase).lower()
    if args.max_patients is not None:
        cfg["data"]["max_patients"] = int(args.max_patients)

    seed = int(cfg.get("seed", 42))
    seed_everything(seed, deterministic=True)
    os.makedirs(args.output_dir, exist_ok=True)

    dcfg = cfg["data"]
    mcfg = cfg["model"]
    phase_mode = str(dcfg.get("phase", "all")).lower()
    use_phase_cond = bool(mcfg.get("use_phase_cond", False))

    splits = discover_and_split_patients(
        data_root=args.data_root,
        max_patients=dcfg.get("max_patients"),
        max_val_patients=dcfg.get("max_val_patients", 20),
        max_test_patients=dcfg.get("max_test_patients", 20),
        train_ratio=float(dcfg.get("train_ratio", 0.70)),
        val_ratio=float(dcfg.get("val_ratio", 0.15)),
        seed=seed,
    )
    hu_window = tuple(float(x) for x in dcfg.get("hu_window", [-1000.0, 1000.0]))
    hu_min, hu_max = hu_window
    patch_size = tuple(int(x) for x in dcfg.get("patch_size", [32, 128, 128]))

    test_ds = MCTPhaseVolumeDataset(
        splits["test"],
        phase=phase_mode,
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

    seg_cache_dir = args.gt_seg_cache_dir or os.path.join(args.output_dir, "_gt_totalseg_cache")
    per_case_rows: List[Dict[str, object]] = []
    per_phase_buckets: Dict[str, Dict[str, List[float]]] = {}

    for batch in test_loader:
        pid = str(batch["patient_id"][0])
        subtype = str(batch["subtype"][0])
        pname = str(batch["phase_name"][0]).upper()
        phase_id = int(batch["phase_id"][0]) if use_phase_cond else None
        target_path = str(batch["target_path"][0])

        ncct = batch["ncct"].to(device)
        target = batch["target"].to(device)
        liver_mask: Optional[np.ndarray] = batch["liver_mask"].numpy()[0, 0] > 0 if "liver_mask" in batch else None
        tumor_mask: Optional[np.ndarray] = batch["tumor_mask"].numpy()[0, 0] > 0 if "tumor_mask" in batch else None

        t0 = time.time()
        pred = sliding_window_infer_3d(
            net_g, ncct, phase_id=phase_id, patch_size=patch_size, overlap=(8, 32, 32), use_amp=use_amp
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_sec = time.time() - t0

        pred_hu = norm_to_hu(pred.cpu().numpy()[0, 0], hu_min, hu_max)
        gt_hu = norm_to_hu(target.cpu().numpy()[0, 0], hu_min, hu_max)
        body_mask = build_clean_body_mask(gt_hu)

        dw = evaluate_dual_window_metrics(pred_hu, gt_hu, body_mask)
        row: Dict[str, object] = {
            "patient_id": pid,
            "subtype": subtype,
            "phase": pname,
            "infer_sec": round(infer_sec, 4),
            **dw,
        }

        if not args.no_lpips:
            row["soft_lpips"] = compute_lpips_volume(
                pred_hu, gt_hu, body_mask, device=("cuda" if device.type == "cuda" else "cpu")
            )

        if args.save_nifti:
            import nibabel as nib

            affine = _load_affine(target_path)
            phase_dir = os.path.join(args.output_dir, "pred_nifti", pname)
            os.makedirs(phase_dir, exist_ok=True)
            vol_whd = np.transpose(pred_hu.astype(np.float32), (2, 1, 0))
            nib.save(nib.Nifti1Image(vol_whd, affine), os.path.join(phase_dir, f"{pid}_{pname}_pred.nii.gz"))

        if args.eval_dice:
            affine = _load_affine(target_path)
            cache_file = os.path.join(seg_cache_dir, f"{pid}_{pname}.npz")
            dice_res = evaluate_totalseg_dice(
                pred_hu,
                gt_hu,
                affine=affine,
                gt_cache_path=cache_file,
                fast=True,
                device=("gpu" if device.type == "cuda" else "cpu"),
            )
            row.update(dice_res)

        if liver_mask is not None and np.any(liver_mask):
            lm = evaluate_window_metrics(pred_hu, gt_hu, liver_mask, *SOFT_WINDOW_HU)
            row["liver_mae"] = lm["mae"]
            row["liver_psnr"] = lm["psnr"]
            row["liver_ssim"] = lm["ssim"]
        if tumor_mask is not None and np.any(tumor_mask):
            tm = evaluate_window_metrics(pred_hu, gt_hu, tumor_mask, *SOFT_WINDOW_HU)
            row["tumor_mae"] = tm["mae"]
            row["tumor_psnr"] = tm["psnr"]
            row["tumor_ssim"] = tm["ssim"]

        per_case_rows.append(row)

        bucket = per_phase_buckets.setdefault(pname, {})
        for k, v in row.items():
            if isinstance(v, (int, float)) and not np.isnan(float(v)):
                bucket.setdefault(k, []).append(float(v))

    csv_path = os.path.join(args.output_dir, "test_per_case.csv")
    if per_case_rows:
        # Union of all fieldnames in case some organs are absent on certain scans
        fieldnames: List[str] = []
        for r in per_case_rows:
            for k in r.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(per_case_rows)

    phase_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for pname, metrics_dict in sorted(per_phase_buckets.items()):
        phase_summary[pname] = {
            "mean": {k: round(float(np.mean(vs)), 4) for k, vs in metrics_dict.items()},
            "std": {k: round(float(np.std(vs)), 4) for k, vs in metrics_dict.items()},
        }

    summary = {
        "experiment_name": cfg["experiment_name"],
        "phase_mode": phase_mode,
        "params_g": n_params_g,
        "params_g_m": round(n_params_g / 1e6, 4),
        "num_test_pairs": len(per_case_rows),
        "peak_vram_gb": round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)), 3)
        if device.type == "cuda"
        else 0.0,
        "per_phase_summary": phase_summary,
    }
    with open(os.path.join(args.output_dir, "eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Evaluation Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

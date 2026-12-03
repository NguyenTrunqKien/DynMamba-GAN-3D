"""
Standardized Q1 Fair Evaluation Metrics for NCCT -> Multi-Phase CECT Synthesis
Aligned with the Dual-Windowing & Clean Body Mask protocol:
  - Clean Body Mask Omega_B: target_hu > -500 HU -> largest 3D component -> 2D binary_fill_holes.
  - Full Window:        [-1000, 1000] HU (L = 2000.0 HU)
  - Soft-Tissue Window: [-200, 300]   HU (L = 500.0 HU, WL=50, WW=500)
  - Metrics: MAE (HU), RMSE (HU), PSNR (dB), SSIM (Wang et al. 11x11 sigma=1.5), NCC.
  - ROI-level evaluation: Liver / Tumor MAE, PSNR, SSIM.
"""

from typing import Dict, Tuple

import numpy as np

try:
    from scipy import ndimage as ndi
except ImportError:
    ndi = None

try:
    from skimage.metrics import structural_similarity as sk_ssim
except ImportError:
    sk_ssim = None


FULL_WINDOW_HU: Tuple[float, float] = (-1000.0, 1000.0)
SOFT_WINDOW_HU: Tuple[float, float] = (-200.0, 300.0)

SSIM_WIN_SIZE: int = 11
SSIM_SIGMA: float = 1.5
SSIM_K1: float = 0.01
SSIM_K2: float = 0.03


def build_clean_body_mask(target_hu: np.ndarray, body_thresh_hu: float = -500.0) -> np.ndarray:
    """Extract patient body mask Omega_B from ground-truth CECT (excluding air & CT table)."""
    raw_mask = target_hu > body_thresh_hu
    if ndi is None or not np.any(raw_mask):
        return raw_mask

    labeled, num_features = ndi.label(raw_mask)
    if num_features > 1:
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        raw_mask = labeled == int(np.argmax(counts))

    if raw_mask.ndim == 3:
        clean_mask = np.zeros_like(raw_mask, dtype=bool)
        for z in range(raw_mask.shape[0]):
            if np.any(raw_mask[z]):
                clean_mask[z] = ndi.binary_fill_holes(raw_mask[z])
        return clean_mask
    return ndi.binary_fill_holes(raw_mask)


def compute_mae_hu(pred_hu: np.ndarray, target_hu: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs(pred_hu[mask].astype(np.float64) - target_hu[mask].astype(np.float64))))


def compute_rmse_hu(pred_hu: np.ndarray, target_hu: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return float("nan")
    sq_err = (pred_hu[mask].astype(np.float64) - target_hu[mask].astype(np.float64)) ** 2
    return float(np.sqrt(np.mean(sq_err)))


def compute_psnr_db(pred_hu: np.ndarray, target_hu: np.ndarray, data_range: float, mask: np.ndarray) -> float:
    if not np.any(mask):
        return float("nan")
    mse = float(np.mean((pred_hu[mask].astype(np.float64) - target_hu[mask].astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * np.log10((data_range**2) / mse))


def compute_ncc(pred_hu: np.ndarray, target_hu: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return float("nan")
    p = pred_hu[mask].astype(np.float64)
    t = target_hu[mask].astype(np.float64)
    p = p - np.mean(p)
    t = t - np.mean(t)
    denom = np.sqrt(np.sum(p**2) * np.sum(t**2))
    if denom <= 1e-12:
        return float("nan")
    return float(np.sum(p * t) / denom)


def compute_masked_ssim_volume(
    pred_hu: np.ndarray,
    target_hu: np.ndarray,
    data_range: float,
    mask: np.ndarray,
    bg_fill_hu: float,
) -> float:
    """Wang et al. SSIM (Gaussian 11x11, sigma=1.5) evaluated strictly inside `mask`."""
    if not np.any(mask):
        return float("nan")

    p_clean = pred_hu.astype(np.float64).copy()
    t_clean = target_hu.astype(np.float64).copy()
    p_clean[~mask] = bg_fill_hu
    t_clean[~mask] = bg_fill_hu

    if sk_ssim is None:
        c1 = (SSIM_K1 * data_range) ** 2
        c2 = (SSIM_K2 * data_range) ** 2
        mu_x = np.mean(p_clean[mask])
        mu_y = np.mean(t_clean[mask])
        sx = np.var(p_clean[mask])
        sy = np.var(t_clean[mask])
        sxy = np.mean((p_clean[mask] - mu_x) * (t_clean[mask] - mu_y))
        return float(((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / max((mu_x**2 + mu_y**2 + c1) * (sx + sy + c2), 1e-12))

    slice_ssim_vals = []
    slice_weights = []
    for z in range(pred_hu.shape[0]):
        m_z = mask[z]
        n_pix = int(np.sum(m_z))
        if n_pix == 0:
            continue

        ys, xs = np.where(m_z)
        y0, y1 = max(0, int(ys.min()) - 5), min(m_z.shape[0], int(ys.max()) + 6)
        x0, x1 = max(0, int(xs.min()) - 5), min(m_z.shape[1], int(xs.max()) + 6)

        if (y1 - y0) < SSIM_WIN_SIZE or (x1 - x0) < SSIM_WIN_SIZE:
            p_crop, t_crop, m_crop = p_clean[z], t_clean[z], m_z
        else:
            p_crop = p_clean[z, y0:y1, x0:x1]
            t_crop = t_clean[z, y0:y1, x0:x1]
            m_crop = m_z[y0:y1, x0:x1]

        _, ssim_map = sk_ssim(
            p_crop,
            t_crop,
            data_range=data_range,
            gaussian_weights=True,
            sigma=SSIM_SIGMA,
            use_sample_covariance=False,
            win_size=SSIM_WIN_SIZE,
            K1=SSIM_K1,
            K2=SSIM_K2,
            full=True,
        )
        slice_ssim_vals.append(float(np.mean(ssim_map[m_crop])))
        slice_weights.append(n_pix)

    if not slice_ssim_vals:
        return float("nan")
    return float(np.average(slice_ssim_vals, weights=slice_weights))


def evaluate_window_metrics(
    pred_hu: np.ndarray,
    target_hu: np.ndarray,
    mask: np.ndarray,
    win_min: float,
    win_max: float,
) -> Dict[str, float]:
    """Compute (MAE, RMSE, PSNR, SSIM, NCC) clipped to [win_min, win_max] inside `mask`."""
    data_range = float(win_max - win_min)
    p_w = np.clip(pred_hu.astype(np.float64), win_min, win_max)
    t_w = np.clip(target_hu.astype(np.float64), win_min, win_max)
    return {
        "mae": compute_mae_hu(p_w, t_w, mask),
        "rmse": compute_rmse_hu(p_w, t_w, mask),
        "psnr": compute_psnr_db(p_w, t_w, data_range, mask),
        "ssim": compute_masked_ssim_volume(p_w, t_w, data_range, mask, bg_fill_hu=win_min),
        "ncc": compute_ncc(p_w, t_w, mask),
    }


def evaluate_dual_window_metrics(
    pred_hu: np.ndarray,
    target_hu: np.ndarray,
    body_mask: np.ndarray,
) -> Dict[str, float]:
    """Compute both Full Window [-1000, 1000] and Soft-Tissue Window [-200, 300] inside `body_mask`."""
    full_m = evaluate_window_metrics(pred_hu, target_hu, body_mask, *FULL_WINDOW_HU)
    soft_m = evaluate_window_metrics(pred_hu, target_hu, body_mask, *SOFT_WINDOW_HU)
    out: Dict[str, float] = {}
    for k, v in full_m.items():
        out[f"full_{k}"] = v
    for k, v in soft_m.items():
        out[f"soft_{k}"] = v
    return out

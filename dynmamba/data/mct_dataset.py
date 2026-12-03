import csv
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


PHASE_ALIASES = {
    "NC": ["nc", "ncct", "non_contrast", "non-contrast", "noncontrast", "plain"],
    "AP": ["ap", "art", "arterial", "artery"],
    "PVP": ["pvp", "vp", "ven", "venous", "portal", "portal_venous"],
    "DP": ["dp", "del", "delay", "delayed", "equilibrium"],
    "LIVER": ["liver", "liver_mask", "mask_liver", "organ_liver"],
    "TUMOR": ["tumor", "tumor_mask", "mask_tumor", "lesion", "seg"],
}


def hu_to_norm(arr: np.ndarray, hu_min: float = -1000.0, hu_max: float = 1000.0) -> np.ndarray:
    """Clip HU window and scale linearly to [-1.0, 1.0]."""
    clipped = np.clip(arr.astype(np.float32), hu_min, hu_max)
    return 2.0 * (clipped - hu_min) / (hu_max - hu_min) - 1.0


def norm_to_hu(arr: np.ndarray, hu_min: float = -1000.0, hu_max: float = 1000.0) -> np.ndarray:
    """Invert [-1.0, 1.0] normalization back to Hounsfield Units."""
    return 0.5 * (arr.astype(np.float32) + 1.0) * (hu_max - hu_min) + hu_min


def load_nifti_dhw(path: str) -> np.ndarray:
    """Load a 3D NIfTI file as float32 array in (D, H, W) order."""
    try:
        import nibabel as nib

        img = nib.load(path)
        data = np.asarray(img.get_fdata(), dtype=np.float32)
        if data.ndim == 4:
            data = data[..., 0]
        return np.transpose(data, (2, 1, 0)).copy()
    except ImportError:
        import SimpleITK as sitk

        img = sitk.ReadImage(path)
        data = sitk.GetArrayFromImage(img).astype(np.float32)
        if data.ndim == 4:
            data = data[0]
        return data


def _match_phase_file(files: List[Path], aliases: List[str]) -> Optional[Path]:
    """Find best matching NIfTI file in patient directory for a phase/mask."""
    scored: List[Tuple[int, Path]] = []
    for p in files:
        stem = p.name.lower()
        for ext in (".nii.gz", ".nii"):
            if stem.endswith(ext):
                stem = stem[: -len(ext)]
                break
        tokens = [t for t in stem.replace("-", "_").split("_") if t]
        for idx, alias in enumerate(aliases):
            if stem == alias or alias in tokens:
                scored.append((idx, p))
                break
            elif alias in stem:
                scored.append((idx + 100, p))
                break
    if not scored:
        return None
    scored.sort(key=lambda x: (x[0], len(x[1].name)))
    return scored[0][1]


def _discover_from_manifest(data_root: Path) -> Optional[Tuple[Dict[str, List[Dict[str, Optional[str]]]], bool]]:
    manifest = data_root / "manifest.csv"
    if not manifest.is_file():
        return None

    by_split: Dict[str, List[Dict[str, Optional[str]]]] = {"train": [], "val": [], "test": []}
    flat: List[Dict[str, Optional[str]]] = []
    has_split_col = False

    with open(manifest, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = row.get("patient_id") or row.get("case_id") or row.get("id")
            if not pid:
                continue

            def _resolve(key_opts: Sequence[str]) -> Optional[str]:
                for k in key_opts:
                    val = row.get(k)
                    if val:
                        p = Path(val)
                        return str(p if p.is_absolute() else (data_root / p))
                return None

            nc = _resolve(["nc", "NC", "ncct", "NCCT"])
            ap = _resolve(["ap", "AP", "art", "arterial"])
            pvp = _resolve(["pvp", "PVP", "ven", "venous"])
            dp = _resolve(["dp", "DP", "del", "delayed"])
            if not (nc and ap and pvp and dp):
                continue

            rec: Dict[str, Optional[str]] = {
                "patient_id": str(pid),
                "NC": nc,
                "AP": ap,
                "PVP": pvp,
                "DP": dp,
                "LIVER": _resolve(["liver_mask", "liver", "LIVER"]),
                "TUMOR": _resolve(["tumor_mask", "tumor", "TUMOR"]),
                "subtype": row.get("subtype", "unknown"),
            }
            split_val = (row.get("split") or "").strip().lower()
            if split_val in ("train", "val", "test"):
                has_split_col = True
                by_split[split_val].append(rec)
            else:
                flat.append(rec)

    if has_split_col:
        for k in by_split:
            by_split[k].sort(key=lambda r: r["patient_id"] or "")
        return by_split, True

    if flat:
        flat.sort(key=lambda r: r["patient_id"] or "")
        return {"all": flat}, False
    return None


def _scan_patient_folder(folder: Path) -> List[Dict[str, Optional[str]]]:
    records: List[Dict[str, Optional[str]]] = []
    if not folder.is_dir():
        return records
    for pdir in sorted([p for p in folder.iterdir() if p.is_dir()], key=lambda p: p.name):
        niftis = sorted(list(pdir.rglob("*.nii.gz")) + list(pdir.rglob("*.nii")))
        if not niftis:
            continue
        reg_niftis = [f for f in niftis if "reg" in str(f.parent).lower() or "proc" in str(f.parent).lower()]
        pool = reg_niftis if len(reg_niftis) >= 4 else niftis

        nc = _match_phase_file(pool, PHASE_ALIASES["NC"])
        ap = _match_phase_file(pool, PHASE_ALIASES["AP"])
        pvp = _match_phase_file(pool, PHASE_ALIASES["PVP"])
        dp = _match_phase_file(pool, PHASE_ALIASES["DP"])
        if nc and ap and pvp and dp:
            liver = _match_phase_file(niftis, PHASE_ALIASES["LIVER"])
            tumor = _match_phase_file(niftis, PHASE_ALIASES["TUMOR"])
            records.append({
                "patient_id": pdir.name,
                "NC": str(nc),
                "AP": str(ap),
                "PVP": str(pvp),
                "DP": str(dp),
                "LIVER": str(liver) if liver else None,
                "TUMOR": str(tumor) if tumor else None,
                "subtype": "unknown",
            })
    return records


def discover_and_split_patients(
    data_root: str,
    max_patients: Optional[int] = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
    save_split_path: Optional[str] = None,
) -> Dict[str, List[Dict[str, Optional[str]]]]:
    """
    Load train / val / test splits for MCT-LTDiag:
    - If `manifest.csv` has a `split` column OR `data_root` has `train/`, `val/`, `test/` folders,
      `val` and `test` are preserved 100% intact, and `max_patients` caps ONLY the `train` split
      (deterministically sampled using `seed`).
    - Otherwise, splits the flat patient list into train / val / test first, then caps ONLY `train`
      to `max_patients`.
    """
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {data_root}")

    rng = random.Random(seed)
    manifest_res = _discover_from_manifest(root)

    if manifest_res is not None:
        data_dict, has_splits = manifest_res
        if has_splits:
            train_all = list(data_dict["train"])
            val_all = list(data_dict["val"])
            test_all = list(data_dict["test"])
        else:
            all_patients = list(data_dict["all"])
            rng.shuffle(all_patients)
            n = len(all_patients)
            n_train = max(1, int(round(n * train_ratio)))
            n_val = max(1, int(round(n * val_ratio)))
            if n_train + n_val >= n:
                n_val = 1
                n_train = max(1, n - 2)
            train_all = all_patients[:n_train]
            val_all = all_patients[n_train : n_train + n_val]
            test_all = all_patients[n_train + n_val :]
    elif (root / "train").is_dir() and (root / "val").is_dir() and (root / "test").is_dir():
        train_all = _scan_patient_folder(root / "train")
        val_all = _scan_patient_folder(root / "val")
        test_all = _scan_patient_folder(root / "test")
    else:
        all_patients = _scan_patient_folder(root)
        if len(all_patients) < 3:
            raise RuntimeError(
                f"No valid 4-phase (NC, AP, PVP, DP) patients found under {data_root}."
            )
        rng.shuffle(all_patients)
        n = len(all_patients)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_train + n_val >= n:
            n_val = 1
            n_train = max(1, n - 2)
        train_all = all_patients[:n_train]
        val_all = all_patients[n_train : n_train + n_val]
        test_all = all_patients[n_train + n_val :]

    # Cap ONLY the train split to max_patients deterministically
    train_shuffled = list(train_all)
    rng.shuffle(train_shuffled)
    if max_patients is not None and max_patients > 0:
        train_selected = sorted(
            train_shuffled[: min(max_patients, len(train_shuffled))],
            key=lambda r: r["patient_id"] or "",
        )
    else:
        train_selected = sorted(train_shuffled, key=lambda r: r["patient_id"] or "")

    splits = {
        "train": train_selected,
        "val": val_all,
        "test": test_all,
    }

    if save_split_path is not None:
        os.makedirs(os.path.dirname(save_split_path), exist_ok=True)
        with open(save_split_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "seed": seed,
                    "max_train_patients": max_patients,
                    "counts": {k: len(v) for k, v in splits.items()},
                    "patient_ids": {k: [x["patient_id"] for x in v] for k, v in splits.items()},
                },
                f,
                indent=2,
            )
    return splits


def _align_to_shape(vol: np.ndarray, target_shape: Tuple[int, int, int], is_mask: bool = False) -> np.ndarray:
    """Align a 3D (D, H, W) volume to the reference PVP shape if shapes differ."""
    if vol.shape == target_shape:
        return vol
    t = torch.from_numpy(np.ascontiguousarray(vol, dtype=np.float32))[None, None, ...]
    if is_mask:
        out = torch.nn.functional.interpolate(t, size=target_shape, mode="nearest")
    else:
        out = torch.nn.functional.interpolate(t, size=target_shape, mode="trilinear", align_corners=False)
    return out[0, 0].numpy().astype(np.float32)


def _pad_to_min_shape(vols: List[np.ndarray], min_shape: Tuple[int, int, int], pad_val: float = -1.0) -> List[np.ndarray]:
    d, h, w = vols[0].shape
    pd = max(0, min_shape[0] - d)
    ph = max(0, min_shape[1] - h)
    pw = max(0, min_shape[2] - w)
    if pd == 0 and ph == 0 and pw == 0:
        return vols
    pad_cfg = ((0, pd), (0, ph), (0, pw))
    return [np.pad(v, pad_cfg, mode="constant", constant_values=pad_val) for v in vols]


class MCTPatchDataset(Dataset):
    """
    3D Patch dataset (default 32x128x128) for training Unified Multi-Phase DynMamba-GAN.
    Returns:
        ncct: (1, D, H, W) in [-1, 1]
        cect: (3, D, H, W) ordered [AP, PVP, DP] in [-1, 1]
        roi_mask: (1, D, H, W) float32 (liver/tumor union if available, else soft-tissue fallback)
    """

    def __init__(
        self,
        records: List[Dict[str, Optional[str]]],
        patch_size: Tuple[int, int, int] = (32, 128, 128),
        patches_per_volume: int = 16,
        hu_window: Tuple[float, float] = (-1000.0, 1000.0),
        fg_sample_prob: float = 0.70,
        augment: bool = True,
        seed: int = 42,
        cache_in_ram: bool = False,
        input_is_normalized: bool = True,
    ):
        self.records = records
        self.patch_size = tuple(int(x) for x in patch_size)
        self.patches_per_volume = int(patches_per_volume)
        self.hu_min, self.hu_max = float(hu_window[0]), float(hu_window[1])
        self.fg_sample_prob = float(fg_sample_prob)
        self.augment = augment
        self.base_seed = int(seed)
        self.cache_in_ram = cache_in_ram
        self.input_is_normalized = bool(input_is_normalized)
        self._cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self.records) * self.patches_per_volume

    def _load_norm(self, path: str) -> np.ndarray:
        arr = load_nifti_dhw(path)
        if self.input_is_normalized:
            return np.clip(arr, -1.0, 1.0).astype(np.float32)
        return hu_to_norm(arr, self.hu_min, self.hu_max)

    def _load_patient(self, rec: Dict[str, Optional[str]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pid = rec["patient_id"]
        if self.cache_in_ram and pid in self._cache:
            return self._cache[pid]

        nc = self._load_norm(rec["NC"])
        ap = self._load_norm(rec["AP"])
        pvp = self._load_norm(rec["PVP"])
        dp = self._load_norm(rec["DP"])

        ref_shape = pvp.shape
        nc = _align_to_shape(nc, ref_shape, is_mask=False)
        ap = _align_to_shape(ap, ref_shape, is_mask=False)
        dp = _align_to_shape(dp, ref_shape, is_mask=False)

        if rec.get("LIVER"):
            roi = _align_to_shape((load_nifti_dhw(rec["LIVER"]) > 0).astype(np.float32), ref_shape, is_mask=True)
        elif rec.get("TUMOR"):
            roi = _align_to_shape((load_nifti_dhw(rec["TUMOR"]) > 0).astype(np.float32), ref_shape, is_mask=True)
        else:
            thresh = hu_to_norm(np.array([-200.0], dtype=np.float32), self.hu_min, self.hu_max)[0]
            roi = (nc > thresh).astype(np.float32)

        nc, ap, pvp, dp = _pad_to_min_shape([nc, ap, pvp, dp], self.patch_size, pad_val=-1.0)
        [roi] = _pad_to_min_shape([roi], self.patch_size, pad_val=0.0)

        cect = np.stack([ap, pvp, dp], axis=0)
        if self.cache_in_ram:
            self._cache[pid] = (nc, cect, roi)
        return nc, cect, roi

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        vol_idx = idx // self.patches_per_volume
        rec = self.records[vol_idx]
        nc, cect, roi = self._load_patient(rec)

        pd, ph, pw = self.patch_size
        d, h, w = nc.shape

        if random.random() < self.fg_sample_prob:
            coords = np.argwhere(roi > 0)
            if len(coords) > 0:
                cz, cy, cx = coords[random.randrange(len(coords))]
                z0 = int(np.clip(cz - pd // 2, 0, d - pd))
                y0 = int(np.clip(cy - ph // 2, 0, h - ph))
                x0 = int(np.clip(cx - pw // 2, 0, w - pw))
            else:
                z0 = random.randint(0, d - pd)
                y0 = random.randint(0, h - ph)
                x0 = random.randint(0, w - pw)
        else:
            z0 = random.randint(0, d - pd)
            y0 = random.randint(0, h - ph)
            x0 = random.randint(0, w - pw)

        nc_p = nc[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw][None, ...]
        cect_p = cect[:, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw]
        roi_p = roi[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw][None, ...]

        if self.augment:
            if random.random() < 0.5:
                nc_p = nc_p[:, :, ::-1, :].copy()
                cect_p = cect_p[:, :, ::-1, :].copy()
                roi_p = roi_p[:, :, ::-1, :].copy()
            if random.random() < 0.5:
                nc_p = nc_p[:, :, :, ::-1].copy()
                cect_p = cect_p[:, :, :, ::-1].copy()
                roi_p = roi_p[:, :, :, ::-1].copy()

        return {
            "ncct": torch.from_numpy(np.ascontiguousarray(nc_p)),
            "cect": torch.from_numpy(np.ascontiguousarray(cect_p)),
            "roi_mask": torch.from_numpy(np.ascontiguousarray(roi_p)),
        }


class MCTVolumeDataset(Dataset):
    """Full 3D volume dataset for validation and sliding-window evaluation."""

    def __init__(
        self,
        records: List[Dict[str, Optional[str]]],
        hu_window: Tuple[float, float] = (-1000.0, 1000.0),
        input_is_normalized: bool = True,
    ):
        self.records = records
        self.hu_min, self.hu_max = float(hu_window[0]), float(hu_window[1])
        self.input_is_normalized = bool(input_is_normalized)

    def __len__(self) -> int:
        return len(self.records)

    def _load_norm(self, path: str) -> np.ndarray:
        arr = load_nifti_dhw(path)
        if self.input_is_normalized:
            return np.clip(arr, -1.0, 1.0).astype(np.float32)
        return hu_to_norm(arr, self.hu_min, self.hu_max)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        rec = self.records[idx]
        nc = self._load_norm(rec["NC"])
        ap = self._load_norm(rec["AP"])
        pvp = self._load_norm(rec["PVP"])
        dp = self._load_norm(rec["DP"])

        ref_shape = pvp.shape
        nc = _align_to_shape(nc, ref_shape, is_mask=False)
        ap = _align_to_shape(ap, ref_shape, is_mask=False)
        dp = _align_to_shape(dp, ref_shape, is_mask=False)

        cect = np.stack([ap, pvp, dp], axis=0)
        out: Dict[str, object] = {
            "patient_id": rec["patient_id"],
            "subtype": rec.get("subtype", "unknown"),
            "ncct": torch.from_numpy(nc[None, ...]),
            "cect": torch.from_numpy(cect),
        }
        if rec.get("LIVER"):
            lm = _align_to_shape((load_nifti_dhw(rec["LIVER"]) > 0).astype(np.float32), ref_shape, is_mask=True)
            out["liver_mask"] = torch.from_numpy(lm[None, ...])
        if rec.get("TUMOR"):
            tm = _align_to_shape((load_nifti_dhw(rec["TUMOR"]) > 0).astype(np.float32), ref_shape, is_mask=True)
            out["tumor_mask"] = torch.from_numpy(tm[None, ...])
        return out

# DynMamba-GAN-3D

Phase-Conditioned Unified 3D Mamba-GAN for synthesizing multi-phase contrast-enhanced CT (**AP, PVP, DP**) from non-contrast CT (**NCCT**) using a single shared 3D model.

## Overview
- **Single-Phase Baselines (`--phase ap | pvp | dp`)**: Original `3D U-Net GAN` and `3D nnMamba-GAN` (`out_ch=1`, no Phase-FiLM), trained independently per phase (`3 ×` models).
- **Unified Phase-Conditioned Model (`--phase all`)**: 1 shared 3D `DynMamba-GAN` (`channels=16`, `blocks=2`, `InstanceNorm3d`) modulated by **Phase-FiLM** ($p \in \{\text{AP, PVP, DP}\}$) and a linear $\Delta\text{HU}$ residual head, reducing total parameters by **$3\times$**.
- **3D Patch Format**: `32 × 128 × 128` (`D × H × W`) with Gaussian-weighted 3D sliding-window inference.
- **Reproducibility**: Deterministic train-patient sampling (`--max_patients N`) and DataLoader seeding via `--seed`, keeping `val` and `test` splits intact.

## Quick Start

### 1. Smoke Test
```bash
python smoke_test.py
```

### 2. Training Single-Phase Baselines (`--phase ap | pvp | dp`)
```bash
python train_dynmamba.py --config configs/baseline_01_unet3d_gan.yaml --phase pvp --data_root /path/to/MCT --output_dir runs/unet_pvp --max_patients 70 --seed 42
python train_dynmamba.py --config configs/baseline_02_nnmamba_gan.yaml --phase pvp --data_root /path/to/MCT --output_dir runs/nnmamba_pvp --max_patients 70 --seed 42
```

### 3. Training Unified Phase-Conditioned Model (`--phase all`)
```bash
python train_dynmamba.py --config configs/unified_03_full.yaml --phase all --data_root /path/to/MCT --output_dir runs/unified_full --max_patients 70 --seed 42
```

### 4. 3D Volume Evaluation
```bash
python eval_dynmamba.py --config configs/unified_03_full.yaml --phase all --checkpoint runs/unified_full/best.pt --data_root /path/to/MCT --output_dir runs/unified_full/eval --max_patients 70 --seed 42
```

# DynMamba-GAN-3D

Unified 3D Mamba-GAN framework for single-forward multi-phase contrast-enhanced CT (**AP, PVP, DP**) synthesis from non-contrast CT (**NCCT**) on abdominal multi-phase CT datasets (e.g., MCT-LTDiag).

## Overview
- **Task**: 3D cross-phase CT synthesis (`NCCT → [AP, PVP, DP]` in a single forward pass).
- **Backbone**: Lightweight 3D `nnMamba` encoder-decoder (`channels=16`, `blocks=2`, `InstanceNorm3d`) with a linear 3-channel $\Delta\text{HU}$ residual head and a 4-channel 3D PatchGAN discriminator (`[NCCT, AP, PVP, DP]`).
- **3D Patch Format**: `32 × 128 × 128` (`D × H × W`) with Gaussian-weighted 3D sliding-window inference.
- **Reproducibility**: Deterministic patient-level splitting and DataLoader seeding via `--seed`.

## Repository Structure
- `nnMamba.py`: 3D `DynMambaGenerator3D` and `UNet3DGenerator` backbones.
- `dynmamba/models/`: 4-channel `PatchGAN3D`, objective functions, model builder, and 3D sliding-window inference.
- `dynmamba/data/mct_dataset.py`: NIfTI loader, HU windowing, and deterministic patient-level splitting (`--max_patients`).
- `configs/`: Configuration files for baseline and ablation experiments.
- `train_dynmamba.py` / `eval_dynmamba.py` / `smoke_test.py`: Entrypoints for training, 3D volume evaluation, and verification.

## Quick Start

### 1. Smoke Test
```bash
python smoke_test.py
```

### 2. Training
```bash
python train_dynmamba.py \
  --config configs/ablation_04_dynmamba_gan_full.yaml \
  --data_root /path/to/MCT-LTDiag \
  --output_dir runs/exp01 \
  --seed 42
```

### 3. 3D Volume Evaluation
```bash
python eval_dynmamba.py \
  --config configs/ablation_04_dynmamba_gan_full.yaml \
  --checkpoint runs/exp01/best.pt \
  --data_root /path/to/MCT-LTDiag \
  --output_dir runs/exp01/eval
```

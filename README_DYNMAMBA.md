# DynMamba-GAN-3D (Fully3D 2027)

Unified **3D DynMamba-GAN** synthesizing 3 CECT phases (**AP, PVP, DP**) simultaneously from **NCCT** in a single forward pass, trained on **MCT-LTDiag**.

## Key Architectural Upgrades over `nnMamba`
1. **Linear 3-Channel $\Delta\text{HU}$ Output Head (`nnMamba.py`)**: Replaced `conv8` (`DoubleConv` with `Norm + ReLU`) with `out_refine` + `Conv3d(channels, 3, kernel_size=1)` predicting $[\Delta\hat{I}_{\text{AP}}, \Delta\hat{I}_{\text{PVP}}, \Delta\hat{I}_{\text{DP}}]$ clamped around NCCT in `[-1, 1]`.
2. **Batch-Independent Normalization**: Replaced all `BatchNorm3d` with `InstanceNorm3d(affine=True)` for small-batch (`batch_size=2`) 3D patch training on Kaggle T4.
3. **4-Channel 3D PatchGAN (`dynmamba/models/patchgan3d.py`)**: Jointly evaluates `[NCCT, AP, PVP, DP]` with LSGAN.
4. **Inter-Phase Dynamics Loss $\mathcal{L}_{\text{dyn}}$ (`dynmamba/models/losses.py`)**: Enforces `(PVP - AP)` and `(DP - PVP)` contrast wash-in/wash-out trajectories.
5. **Reproducible Subset & Seed Control (`dynmamba/utils/seed.py`, `dynmamba/data/mct_dataset.py`)**: Deterministic `seed=42` patient-level splitting supporting `--max_patients N`.

## Unified Kaggle T4 Training Defaults
* Backbone: `channels=16`, `blocks=2`
* Patch: `32 × 128 × 128`, `AMP fp16`, `batch_size=2`, `grad_accum_steps=4`
* Schedule: `20 epochs`, `Polynomial Decay (p=0.9)`, `gan_warmup_epochs=2`
* Loss: $\lambda_{\text{adv}}=1.0$, $\lambda_{\text{pix}}=100.0$, $\lambda_{\text{dyn}}=30.0$

## Quick Start (Kaggle T4)

```bash
# 1. Smoke test all 5 ablation configs
python smoke_test.py --small

# 2. Train Proposed Full 3D DynMamba-GAN on N=100 MCT-LTDiag patients
python train_dynmamba.py \
  --config configs/ablation_04_dynmamba_gan_full.yaml \
  --data_root /kaggle/input/mct-ltdiag \
  --output_dir runs/ablation_04_full \
  --max_patients 100 \
  --seed 42

# 3. Evaluate 3D sliding-window + ROI HU + TAC metrics
python eval_dynmamba.py \
  --config configs/ablation_04_dynmamba_gan_full.yaml \
  --checkpoint runs/ablation_04_full/best.pt \
  --data_root /kaggle/input/mct-ltdiag \
  --output_dir runs/ablation_04_full/eval \
  --max_patients 100 \
  --seed 42
```

## Included Ablation Configs (`configs/`)
1. `ablation_01_unet3d_gan.yaml`: 3D U-Net GAN baseline (`use_mamba=False`, `lambda_dyn=0`)
2. `ablation_02_nnmamba_l1.yaml`: 3D nnMamba L1-only baseline (`use_gan=False`, `lambda_dyn=0`)
3. `ablation_03_nnmamba_gan_nodyn.yaml`: 3D nnMamba + PatchGAN (`lambda_dyn=0`)
4. `ablation_04_dynmamba_gan_full.yaml`: **Proposed Full 3D DynMamba-GAN** (`lambda_dyn=30.0`, `residual_delta=True`)
5. `ablation_05_dynmamba_gan_direct.yaml`: Direct synthesis ablation (`residual_delta=False`)

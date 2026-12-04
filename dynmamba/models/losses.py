from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GANLoss3D(nn.Module):
    """3D Adversarial loss supporting LSGAN (default, AMP-safe) and vanilla BCEWithLogits."""

    def __init__(self, gan_mode: str = "lsgan"):
        super().__init__()
        self.gan_mode = gan_mode.lower()
        if self.gan_mode == "lsgan":
            self.loss = nn.MSELoss()
        elif self.gan_mode == "vanilla":
            self.loss = nn.BCEWithLogitsLoss()
        else:
            raise ValueError(f"Unsupported gan_mode: {gan_mode}")

    def forward(self, prediction: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        pred_f32 = prediction.float()
        target = torch.ones_like(pred_f32) if target_is_real else torch.zeros_like(pred_f32)
        return self.loss(pred_f32, target)


class PhaseAwareLoss(nn.Module):
    """
    Composite Generator objective for both Single-Phase Baselines and Unified Phase-Conditioned 3D DynMamba-GAN:
        L_G = lambda_adv * L_adv + lambda_pix * L_L1 + lambda_sparse * L_sparse + lambda_sep * L_sep
    - L_sparse: enforces sparsity of Delta-HU outside enhancing soft-tissue regions.
    - L_sep: anti-collapse margin regularizer ensuring distinct phase-conditioned responses (AP vs PVP vs DP)
      on the same NCCT anatomy.
    """

    def __init__(
        self,
        lambda_adv: float = 1.0,
        lambda_pix: float = 100.0,
        lambda_sparse: float = 0.0,
        lambda_sep: float = 0.0,
        sep_margin: float = 0.015,
        gan_mode: str = "lsgan",
        roi_weight: float = 1.0,
    ):
        super().__init__()
        self.lambda_adv = float(lambda_adv)
        self.lambda_pix = float(lambda_pix)
        self.lambda_sparse = float(lambda_sparse)
        self.lambda_sep = float(lambda_sep)
        self.sep_margin = float(sep_margin)
        self.roi_weight = float(roi_weight)
        self.gan_loss = GANLoss3D(gan_mode=gan_mode)

    def forward(
        self,
        pred_1p: torch.Tensor,
        target_1p: torch.Tensor,
        ncct: torch.Tensor,
        disc_pred_fake: Optional[torch.Tensor] = None,
        pred_alt: Optional[torch.Tensor] = None,
        use_adv: bool = True,
        roi_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        pred_f = pred_1p.float()
        target_f = target_1p.float()
        ncct_f = ncct.float()

        # 1. Pixel L1 reconstruction
        err_pix = torch.abs(pred_f - target_f)
        if roi_mask is not None and self.roi_weight > 1.0:
            fg = (roi_mask.float() > 0).float()
            w = 1.0 + (self.roi_weight - 1.0) * fg
            loss_pix = (err_pix * w).mean()
        else:
            loss_pix = err_pix.mean()
        total = self.lambda_pix * loss_pix

        # 2. Asymmetric Sparsity regularization on Delta-HU:
        #    - Suppress enhancement in non-enhancing fat/air/bone (ncct < -0.05 or ncct > 0.35)
        #    - Suppress unphysical negative darkening (< -30 HU) inside soft tissue
        #    - Preserve positive arterial/venous enhancement peaks without shrinkage
        if self.lambda_sparse > 0.0:
            delta = pred_f - ncct_f
            non_enh_mask = ((ncct_f < -0.05) | (ncct_f > 0.35)).float()
            soft_mask = 1.0 - non_enh_mask
            loss_bg = (torch.abs(delta) * non_enh_mask).mean()
            loss_neg = (F.relu(-delta - 0.03) * soft_mask).mean()
            loss_sparse = loss_bg + loss_neg
            total = total + self.lambda_sparse * loss_sparse
        else:
            loss_sparse = pred_f.new_zeros(())

        # 3. Enhancement-focused Phase Separation loss (prevents FiLM collapse on enhancing regions)
        if self.lambda_sep > 0.0 and pred_alt is not None:
            diff_p = torch.abs(pred_f - pred_alt.float())
            gt_enh = torch.abs(target_f - ncct_f)
            soft_tissue = ((ncct_f >= -0.05) & (ncct_f <= 0.35)).float()
            enh_weight = (gt_enh + 0.01) * soft_tissue
            mean_sep = (diff_p * enh_weight).sum(dim=(1, 2, 3, 4)) / torch.clamp(
                enh_weight.sum(dim=(1, 2, 3, 4)), min=1.0
            )
            loss_sep = F.relu(self.sep_margin - mean_sep).mean()
            total = total + self.lambda_sep * loss_sep
        else:
            loss_sep = pred_f.new_zeros(())

        # 4. Adversarial PatchGAN loss
        if use_adv and self.lambda_adv > 0.0 and disc_pred_fake is not None:
            loss_adv = self.gan_loss(disc_pred_fake, target_is_real=True)
            total = total + self.lambda_adv * loss_adv
        else:
            loss_adv = pred_f.new_zeros(())

        stats = {
            "g_total": float(total.detach().item()),
            "g_pix": float(loss_pix.detach().item()),
            "g_sparse": float(loss_sparse.detach().item()),
            "g_sep": float(loss_sep.detach().item()),
            "g_adv": float(loss_adv.detach().item()),
        }
        return total, stats

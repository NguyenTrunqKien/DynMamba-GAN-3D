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
    Threshold-free composite Generator objective for Single-Phase Baselines & Unified Phase-Conditioned 3D DynMamba-GAN:
        L_G = lambda_adv * L_adv + lambda_pix * L_L1 + lambda_sparse * L_sparse + lambda_sep * L_sep
    - L_sparse: data-driven static-region sparsity (weighted by exp(-|Delta_GT| / mean(|Delta_GT|)))
      plus non-negative enhancement penalty, avoiding hardcoded HU thresholds.
    - L_sep: dimensionless, scale-invariant relative phase divergence on GT-enhancing regions,
      preventing Phase-FiLM collapse across AP / PVP / DP.
    """

    def __init__(
        self,
        lambda_adv: float = 1.0,
        lambda_pix: float = 100.0,
        lambda_sparse: float = 0.0,
        lambda_sep: float = 0.0,
        sep_margin: float = 0.20,
        gan_mode: str = "lsgan",
        roi_weight: float = 1.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.lambda_adv = float(lambda_adv)
        self.lambda_pix = float(lambda_pix)
        self.lambda_sparse = float(lambda_sparse)
        self.lambda_sep = float(lambda_sep)
        self.sep_margin = float(sep_margin)
        self.roi_weight = float(roi_weight)
        self.eps = float(eps)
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

        gt_enh = torch.abs(target_f - ncct_f)

        # 2. Threshold-free data-driven sparsity on static (non-enhancing) regions + non-negative prior
        if self.lambda_sparse > 0.0:
            delta_pred = pred_f - ncct_f
            scale = gt_enh.mean(dim=(1, 2, 3, 4), keepdim=True) + self.eps
            static_w = torch.exp(-gt_enh / scale)
            loss_sparse = (static_w * torch.abs(delta_pred)).mean() + F.relu(-delta_pred).mean()
            total = total + self.lambda_sparse * loss_sparse
        else:
            loss_sparse = pred_f.new_zeros(())

        # 3. Scale-invariant relative phase separation on GT-enhancing structures
        if self.lambda_sep > 0.0 and pred_alt is not None:
            delta_p = pred_f - ncct_f
            delta_alt = pred_alt.float() - ncct_f
            w_enh = gt_enh / (gt_enh.mean(dim=(1, 2, 3, 4), keepdim=True) + self.eps)

            num = (w_enh * torch.abs(delta_p - delta_alt)).sum(dim=(1, 2, 3, 4))
            den = (
                (w_enh * torch.abs(delta_p)).sum(dim=(1, 2, 3, 4))
                + (w_enh * torch.abs(delta_alt)).sum(dim=(1, 2, 3, 4))
                + self.eps
            )
            rel_div = num / den
            loss_sep = F.relu(self.sep_margin - rel_div).mean()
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

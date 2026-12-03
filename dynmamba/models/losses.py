from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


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


class InterPhaseDynamicsLoss(nn.Module):
    """
    Core multi-phase novelty loss (L_dyn):
    Enforces inter-phase contrast wash-in / wash-out differences (PVP - AP) and (DP - PVP)
    on Delta-HU fields to match the ground-truth Time-Attenuation Curve (TAC).
    """

    def __init__(self, roi_weight: float = 1.0):
        super().__init__()
        self.roi_weight = float(roi_weight)

    def forward(
        self,
        pred_3p: torch.Tensor,
        target_3p: torch.Tensor,
        ncct: torch.Tensor,
        roi_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Compute in float32 to avoid AMP fp16 precision loss on inter-phase differences
        ncct_f = ncct.float()
        delta_pred = pred_3p.float() - ncct_f
        delta_gt = target_3p.float() - ncct_f

        # Channels: 0=AP, 1=PVP, 2=DP
        diff_pred_1 = delta_pred[:, 1:2] - delta_pred[:, 0:1]  # PVP - AP
        diff_gt_1 = delta_gt[:, 1:2] - delta_gt[:, 0:1]

        diff_pred_2 = delta_pred[:, 2:3] - delta_pred[:, 1:2]  # DP - PVP
        diff_gt_2 = delta_gt[:, 2:3] - delta_gt[:, 1:2]

        err = torch.abs(diff_pred_1 - diff_gt_1) + torch.abs(diff_pred_2 - diff_gt_2)

        if roi_mask is not None and self.roi_weight > 1.0:
            weight = 1.0 + (self.roi_weight - 1.0) * (roi_mask.float() > 0).float()
            return (err * weight).mean()
        return err.mean()


class DynMambaLoss(nn.Module):
    """
    Composite Generator objective for 3D DynMamba-GAN:
        L_G = lambda_adv * L_adv + lambda_pix * L_L1 + lambda_dyn * L_dyn
    """

    def __init__(
        self,
        lambda_adv: float = 1.0,
        lambda_pix: float = 100.0,
        lambda_dyn: float = 30.0,
        gan_mode: str = "lsgan",
        roi_weight: float = 1.0,
    ):
        super().__init__()
        self.lambda_adv = float(lambda_adv)
        self.lambda_pix = float(lambda_pix)
        self.lambda_dyn = float(lambda_dyn)
        self.gan_loss = GANLoss3D(gan_mode=gan_mode)
        self.dyn_loss = InterPhaseDynamicsLoss(roi_weight=roi_weight)

    def forward(
        self,
        pred_3p: torch.Tensor,
        target_3p: torch.Tensor,
        ncct: torch.Tensor,
        disc_pred_fake: Optional[torch.Tensor] = None,
        use_adv: bool = True,
        roi_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        pred_f = pred_3p.float()
        target_f = target_3p.float()

        loss_pix = torch.abs(pred_f - target_f).mean()
        total = self.lambda_pix * loss_pix

        if self.lambda_dyn > 0.0:
            loss_dyn = self.dyn_loss(pred_f, target_f, ncct, roi_mask=roi_mask)
            total = total + self.lambda_dyn * loss_dyn
        else:
            loss_dyn = pred_f.new_zeros(())

        if use_adv and self.lambda_adv > 0.0 and disc_pred_fake is not None:
            loss_adv = self.gan_loss(disc_pred_fake, target_is_real=True)
            total = total + self.lambda_adv * loss_adv
        else:
            loss_adv = pred_f.new_zeros(())

        stats = {
            "g_total": float(total.detach().item()),
            "g_pix": float(loss_pix.detach().item()),
            "g_dyn": float(loss_dyn.detach().item()),
            "g_adv": float(loss_adv.detach().item()),
        }
        return total, stats

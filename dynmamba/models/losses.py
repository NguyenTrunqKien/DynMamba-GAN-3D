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


class SoftWindowGrad3DLoss(nn.Module):
    """
    True 3D Soft-Window Gradient Matching Loss (Barnes 1992 windowing):
        L_grad3D = || grad_3D(W_soft(Y_hat)) - grad_3D(W_soft(Y)) ||_1
    Directly matches 3D Sobel derivative fields (z, y, x) within the clinical soft-tissue
    window normalized to [0, 1], preventing L1 intensity blur and preserving Z-axis continuity.
    """

    def __init__(
        self,
        win_lo: float,
        win_hi: float,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.win_lo = float(win_lo)
        self.win_hi = float(win_hi)
        self.eps = float(eps)

        s = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
        d = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32)
        kz = d[:, None, None] * s[None, :, None] * s[None, None, :]
        ky = s[:, None, None] * d[None, :, None] * s[None, None, :]
        kx = s[:, None, None] * s[None, :, None] * d[None, None, :]
        kernels = torch.stack([kz, ky, kx], dim=0).unsqueeze(1) / 16.0
        self.register_buffer("sobel_kernels", kernels, persistent=False)

    def _window_norm(self, x: torch.Tensor) -> torch.Tensor:
        span = max(self.win_hi - self.win_lo, self.eps)
        return (torch.clamp(x, self.win_lo, self.win_hi) - self.win_lo) / span

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p_win = self._window_norm(pred.float())
        t_win = self._window_norm(target.float())
        kernels = self.sobel_kernels.to(device=t_win.device, dtype=torch.float32)
        p_pad = F.pad(p_win, (1, 1, 1, 1, 1, 1), mode="replicate")
        t_pad = F.pad(t_win, (1, 1, 1, 1, 1, 1), mode="replicate")
        grad_pred = F.conv3d(p_pad, kernels, stride=1, padding=0)
        grad_target = F.conv3d(t_pad, kernels, stride=1, padding=0)
        return F.l1_loss(grad_pred, grad_target)


class PhaseAwareLoss(nn.Module):
    """
    Streamlined, threshold-free v4 Physics-Informed Generator objective:
        L_G = lambda_adv * L_adv + lambda_pix * L_L1
              + lambda_grad * L_grad3D + lambda_sparse * L_static
              + lambda_sep * L_sep^{anchor-auto}
    - L_L1: global intensity L1 (with optional ROI weighting).
    - L_grad3D: true 3D Sobel gradient matching on the soft-tissue HU window.
    - L_static: threshold-free static-region attenuation conservation without global negative bias.
    - L_sep: stop-gradient anchor + EMA 2-moment auto-calibrated phase separation margin.
    """

    def __init__(
        self,
        lambda_adv: float = 1.0,
        lambda_pix: float = 100.0,
        lambda_grad: float = 0.0,
        lambda_sparse: float = 0.0,
        lambda_sep: float = 0.0,
        sep_ema_momentum: float = 0.05,
        sep_moment_mode: str = "ema",
        num_phases: int = 3,
        gan_mode: str = "lsgan",
        roi_weight: float = 1.0,
        hu_window: Tuple[float, float] = (-1000.0, 1000.0),
        soft_hu_window: Tuple[float, float] = (-160.0, 240.0),
        eps: float = 1e-6,
    ):
        super().__init__()
        self.lambda_adv = float(lambda_adv)
        self.lambda_pix = float(lambda_pix)
        self.lambda_grad = float(lambda_grad)
        self.lambda_sparse = float(lambda_sparse)
        self.lambda_sep = float(lambda_sep)
        self.sep_ema_momentum = float(sep_ema_momentum)
        self.sep_moment_mode = str(sep_moment_mode).lower()
        if self.sep_moment_mode not in ("ema", "precompute"):
            raise ValueError(f"Unsupported sep_moment_mode: {sep_moment_mode}")
        self.num_phases = int(num_phases)
        self.roi_weight = float(roi_weight)
        self.eps = float(eps)

        hu_min, hu_max = float(hu_window[0]), float(hu_window[1])
        hu_span = max(hu_max - hu_min, 1e-6)
        s_min, s_max = float(soft_hu_window[0]), float(soft_hu_window[1])
        win_lo = 2.0 * (s_min - hu_min) / hu_span - 1.0
        win_hi = 2.0 * (s_max - hu_min) / hu_span - 1.0

        self.gan_loss = GANLoss3D(gan_mode=gan_mode)
        self.grad_loss = (
            SoftWindowGrad3DLoss(win_lo=win_lo, win_hi=win_hi, eps=self.eps)
            if self.lambda_grad > 0.0
            else None
        )
        self.register_buffer("phase_moments", torch.zeros(self.num_phases, 2, dtype=torch.float32))
        self.register_buffer("phase_initialized", torch.zeros(self.num_phases, dtype=torch.bool))

    @staticmethod
    @torch.no_grad()
    def compute_sample_moment(gt_enh_sample: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        e = gt_enh_sample.detach().float()
        w = e / (e.mean() + eps)
        w_sum = w.sum().clamp_min(eps)
        mu = (w * e).sum() / w_sum
        std = torch.sqrt(((w * (e - mu).pow(2)).sum() / w_sum) + eps)
        return torch.stack([mu, std])

    @torch.no_grad()
    def set_phase_moments(self, moments: torch.Tensor) -> None:
        self.phase_moments.copy_(moments.to(device=self.phase_moments.device, dtype=torch.float32))
        self.phase_initialized.fill_(True)

    @torch.no_grad()
    def _update_phase_moments(self, gt_enh: torch.Tensor, phase_id: torch.Tensor) -> None:
        buf_dev = self.phase_moments.device
        for i in range(gt_enh.shape[0]):
            p = int(phase_id[i].item())
            mom = self.compute_sample_moment(gt_enh[i], self.eps).to(device=buf_dev, dtype=torch.float32)
            if not bool(self.phase_initialized[p].item()):
                self.phase_moments[p] = mom
                self.phase_initialized[p] = True
            else:
                self.phase_moments[p] = (
                    (1.0 - self.sep_ema_momentum) * self.phase_moments[p]
                    + self.sep_ema_momentum * mom
                )

    def forward(
        self,
        pred_1p: torch.Tensor,
        target_1p: torch.Tensor,
        ncct: torch.Tensor,
        disc_pred_fake: Optional[torch.Tensor] = None,
        pred_alt: Optional[torch.Tensor] = None,
        phase_id: Optional[torch.Tensor] = None,
        alt_phase_id: Optional[torch.Tensor] = None,
        use_adv: bool = True,
        use_sep: bool = True,
        roi_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        pred_f = pred_1p.float()
        target_f = target_1p.float()
        ncct_f = ncct.float()

        # 1. Global L1 reconstruction (with optional ROI weighting)
        err_pix = torch.abs(pred_f - target_f)
        if roi_mask is not None and self.roi_weight > 1.0:
            fg = (roi_mask.float() > 0).float()
            roi_w = 1.0 + (self.roi_weight - 1.0) * fg
            loss_pix = (err_pix * roi_w).sum() / roi_w.sum().clamp_min(self.eps)
        else:
            loss_pix = err_pix.mean()
        total = self.lambda_pix * loss_pix

        # 2. True 3D Soft-Window Gradient Matching Loss
        if self.grad_loss is not None:
            loss_grad = self.grad_loss(pred_f, target_f)
            total = total + self.lambda_grad * loss_grad
        else:
            loss_grad = pred_f.new_zeros(())

        delta_pred = pred_f - ncct_f
        delta_gt = target_f - ncct_f
        gt_enh = torch.abs(delta_gt)

        # 3. Threshold-free static-region attenuation conservation
        if self.lambda_sparse > 0.0:
            scale = gt_enh.mean(dim=(1, 2, 3, 4), keepdim=True) + self.eps
            static_w = torch.exp(-gt_enh / scale)
            loss_sparse = (static_w * torch.abs(delta_pred)).mean()
            total = total + self.lambda_sparse * loss_sparse
        else:
            loss_sparse = pred_f.new_zeros(())

        # Update 2-moment GT phase prototypes during training (EMA mode only)
        if self.training and phase_id is not None and self.sep_moment_mode == "ema":
            self._update_phase_moments(gt_enh, phase_id)

        # 4. Stop-Gradient Anchor & Moment-Calibrated Phase Separation Loss
        if (
            use_sep
            and self.lambda_sep > 0.0
            and pred_alt is not None
            and phase_id is not None
            and alt_phase_id is not None
        ):
            delta_anchor = delta_pred.detach()
            delta_alt = pred_alt.float() - ncct_f
            w_enh = gt_enh / (gt_enh.mean(dim=(1, 2, 3, 4), keepdim=True) + self.eps)

            num = (w_enh * torch.abs(delta_anchor - delta_alt)).sum(dim=(1, 2, 3, 4))
            den = (
                (w_enh * torch.abs(delta_anchor)).sum(dim=(1, 2, 3, 4))
                + (w_enh * torch.abs(delta_alt)).sum(dim=(1, 2, 3, 4))
                + self.eps
            )
            rel_div = num / den

            p_buf = phase_id.to(self.phase_moments.device)
            alt_buf = alt_phase_id.to(self.phase_moments.device)
            s_p = self.phase_moments[p_buf].to(pred_f.device)
            s_alt = self.phase_moments[alt_buf].to(pred_f.device)
            both_ready = (self.phase_initialized[p_buf] & self.phase_initialized[alt_buf]).to(pred_f.device)

            m_auto = torch.linalg.vector_norm(s_p - s_alt, dim=-1) / (
                torch.linalg.vector_norm(s_p, dim=-1) + torch.linalg.vector_norm(s_alt, dim=-1) + self.eps
            )
            loss_sep = (F.relu(m_auto - rel_div) * both_ready.float()).mean()
            m_auto_val = float((m_auto * both_ready.float()).mean().detach().item())
            total = total + self.lambda_sep * loss_sep
        else:
            loss_sep = pred_f.new_zeros(())
            m_auto_val = 0.0

        # 5. Adversarial PatchGAN loss
        if use_adv and self.lambda_adv > 0.0 and disc_pred_fake is not None:
            loss_adv = self.gan_loss(disc_pred_fake, target_is_real=True)
            total = total + self.lambda_adv * loss_adv
        else:
            loss_adv = pred_f.new_zeros(())

        stats = {
            "g_total": float(total.detach().item()),
            "g_pix": float(loss_pix.detach().item()),
            "g_grad": float(loss_grad.detach().item()),
            "g_sparse": float(loss_sparse.detach().item()),
            "g_sep": float(loss_sep.detach().item()),
            "g_m_auto": m_auto_val,
            "g_adv": float(loss_adv.detach().item()),
        }
        return total, stats

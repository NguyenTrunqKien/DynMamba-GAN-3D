import torch
import torch.nn as nn


class PatchGAN3D(nn.Module):
    """
    3D Joint Multi-Phase PatchGAN Discriminator.
    Takes 4 concatenated 3D channels: [NCCT, AP, PVP, DP] -> patch logits (no sigmoid, for LSGAN).
    """

    def __init__(self, in_ch: int = 4, ndf: int = 32, n_layers: int = 3):
        super().__init__()
        kw = 4
        padw = 1
        layers = [
            nn.Conv3d(in_ch, ndf, kernel_size=kw, stride=2, padding=padw),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2**n, 8)
            layers.extend([
                nn.Conv3d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw, bias=False),
                nn.InstanceNorm3d(ndf * nf_mult, affine=True),
                nn.LeakyReLU(0.2, inplace=True),
            ])

        nf_mult_prev = nf_mult
        nf_mult = min(2**n_layers, 8)
        layers.extend([
            nn.Conv3d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw, bias=False),
            nn.InstanceNorm3d(ndf * nf_mult, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw),
        ])

        self.model = nn.Sequential(*layers)

    def forward(self, ncct: torch.Tensor, cect_3phases: torch.Tensor) -> torch.Tensor:
        """
        Args:
            ncct: (B, 1, D, H, W)
            cect_3phases: (B, 3, D, H, W) ordered [AP, PVP, DP]
        """
        x = torch.cat([ncct, cect_3phases], dim=1)
        return self.model(x)


def init_weights(net: nn.Module, init_type: str = "normal", init_gain: float = 0.02) -> None:
    """Initialize Conv/Linear/Norm weights cleanly for 3D GAN training."""

    def _init_func(m: nn.Module) -> None:
        classname = m.__class__.__name__
        if hasattr(m, "weight") and (classname.find("Conv") != -1 or classname.find("Linear") != -1):
            if init_type == "normal":
                nn.init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == "xavier":
                nn.init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == "kaiming":
                nn.init.kaiming_normal_(m.weight.data, a=0, mode="fan_in")
            else:
                raise NotImplementedError(f"Initialization method [{init_type}] is not implemented")
            if hasattr(m, "bias") and m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
        elif classname.find("InstanceNorm") != -1 or classname.find("BatchNorm") != -1:
            if getattr(m, "weight", None) is not None:
                nn.init.normal_(m.weight.data, 1.0, init_gain)
            if getattr(m, "bias", None) is not None:
                nn.init.constant_(m.bias.data, 0.0)

    net.apply(_init_func)

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _groups(channels: int) -> int:
    for g in (8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class ResidualBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(_groups(out_channels), out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(_groups(out_channels), out_channels)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.skip = (
            nn.Identity() if in_channels == out_channels
            else nn.Conv3d(in_channels, out_channels, 1, bias=False)
        )

    def forward(self, x):
        identity = self.skip(x)
        x = self.act(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return self.act(x + identity)


class AttentionGate3D(nn.Module):
    """Attention gate on an encoder skip, conditioned on decoder features."""
    def __init__(self, skip_channels: int, gate_channels: int, inter_channels: int):
        super().__init__()
        self.skip_proj = nn.Sequential(
            nn.Conv3d(skip_channels, inter_channels, 1, bias=False),
            nn.GroupNorm(_groups(inter_channels), inter_channels),
        )
        self.gate_proj = nn.Sequential(
            nn.Conv3d(gate_channels, inter_channels, 1, bias=False),
            nn.GroupNorm(_groups(inter_channels), inter_channels),
        )
        self.score = nn.Sequential(
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(inter_channels, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, skip, gate):
        attention = self.score(self.skip_proj(skip) + self.gate_proj(gate))
        return skip * attention


class AttentionResidualUNet3D(nn.Module):
    """
    4-level 3D residual U-Net with attention-gated skips and deep supervision.
    Input:  (B, 4, D, H, W)
    Output: main logits, half-resolution auxiliary logits, quarter-resolution
            auxiliary logits. Auxiliary logits are resized by the loss.
    """
    def __init__(self, in_channels=4, num_classes=4, base=8):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8

        self.enc1 = ResidualBlock3D(in_channels, c1)
        self.enc2 = ResidualBlock3D(c1, c2)
        self.enc3 = ResidualBlock3D(c2, c3)
        self.pool = nn.MaxPool3d(2)
        self.bottleneck = ResidualBlock3D(c3, c4)

        self.up3 = nn.ConvTranspose3d(c4, c3, 2, stride=2)
        self.att3 = AttentionGate3D(c3, c3, c3 // 2)
        self.dec3 = ResidualBlock3D(c3 * 2, c3)

        self.up2 = nn.ConvTranspose3d(c3, c2, 2, stride=2)
        self.att2 = AttentionGate3D(c2, c2, c2 // 2)
        self.dec2 = ResidualBlock3D(c2 * 2, c2)

        self.up1 = nn.ConvTranspose3d(c2, c1, 2, stride=2)
        self.att1 = AttentionGate3D(c1, c1, max(1, c1 // 2))
        self.dec1 = ResidualBlock3D(c1 * 2, c1)

        self.head = nn.Conv3d(c1, num_classes, 1)
        self.aux_half = nn.Conv3d(c2, num_classes, 1)
        self.aux_quarter = nn.Conv3d(c3, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        u3 = self.up3(b)
        d3 = self.dec3(torch.cat([u3, self.att3(e3, u3)], dim=1))

        u2 = self.up2(d3)
        d2 = self.dec2(torch.cat([u2, self.att2(e2, u2)], dim=1))

        u1 = self.up1(d2)
        d1 = self.dec1(torch.cat([u1, self.att1(e1, u1)], dim=1))

        main = self.head(d1)
        aux_half = self.aux_half(d2)
        aux_quarter = self.aux_quarter(d3)
        return main, aux_half, aux_quarter


if __name__ == "__main__":
    model = AttentionResidualUNet3D(base=8)
    x = torch.randn(1, 4, 64, 64, 64)
    with torch.no_grad():
        outputs = model(x)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    print("Output shapes:", [tuple(y.shape) for y in outputs])

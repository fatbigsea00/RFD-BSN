"""W-BSN: wavelet blind-spot network.

Two full-resolution blind-spot branches (dilation 2 and 3) are combined with a
wavelet branch. The wavelet branch applies a Haar transform to the features and
processes the LL, LH, HL and HH subbands with separate blind-spot sub-networks
at half resolution before the inverse transform.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CentralMaskedConv2d(nn.Conv2d):
    """Convolution whose centre weight is fixed to zero."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("mask", self.weight.data.clone())
        k = self.weight.shape[-1]
        self.mask.fill_(1)
        self.mask[:, :, k // 2, k // 2] = 0

    def forward(self, x):
        self.weight.data *= self.mask
        return super().forward(x)


class ResidualDilatedBlock(nn.Module):
    def __init__(self, dilation, ch):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, kernel_size=1),
        )

    def forward(self, x):
        return x + self.body(x)


class BlindSpotBranch(nn.Module):
    """Centrally masked convolution followed by dilated residual blocks.

    The dilation equals the offset of the taps of the masked convolution, so
    no later layer can read the centre pixel back.
    """

    def __init__(self, dilation, ch, num_blocks):
        super().__init__()
        layers = [
            CentralMaskedConv2d(ch, ch, kernel_size=2 * dilation - 1, padding=dilation - 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, kernel_size=1),
            nn.ReLU(inplace=True),
        ]
        layers += [ResidualDilatedBlock(dilation, ch) for _ in range(num_blocks)]
        layers += [nn.Conv2d(ch, ch, kernel_size=1), nn.ReLU(inplace=True)]
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return self.body(x)


def haar_dwt(x):
    """(B, C, H, W) -> LL, LH, HL, HH, each (B, C, H/2, W/2). H and W must be even."""
    x00, x01 = x[:, :, 0::2, 0::2], x[:, :, 0::2, 1::2]
    x10, x11 = x[:, :, 1::2, 0::2], x[:, :, 1::2, 1::2]
    ll = (x00 + x01 + x10 + x11) * 0.5
    lh = (x00 + x01 - x10 - x11) * 0.5
    hl = (x00 - x01 + x10 - x11) * 0.5
    hh = (x00 - x01 - x10 + x11) * 0.5
    return ll, lh, hl, hh


def haar_idwt(ll, lh, hl, hh):
    b, c, h, w = ll.shape
    y = ll.new_zeros(b, c, h * 2, w * 2)
    y[:, :, 0::2, 0::2] = (ll + lh + hl + hh) * 0.5
    y[:, :, 0::2, 1::2] = (ll + lh - hl - hh) * 0.5
    y[:, :, 1::2, 0::2] = (ll - lh + hl - hh) * 0.5
    y[:, :, 1::2, 1::2] = (ll - lh - hl + hh) * 0.5
    return y


class HighFrequencyBranches(nn.Module):
    def __init__(self, ch, num_blocks):
        super().__init__()
        self.lh = BlindSpotBranch(2, ch, num_blocks)
        self.hl = BlindSpotBranch(2, ch, num_blocks)
        self.hh = BlindSpotBranch(2, ch, num_blocks)

    def forward(self, lh, hl, hh):
        return self.lh(lh), self.hl(hl), self.hh(hh)


class WBSN(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base_ch=128, num_blocks=9):
        super().__init__()
        ch = base_ch
        sub_blocks = max(2, num_blocks // 2)

        self.head = nn.Sequential(nn.Conv2d(in_ch, ch, kernel_size=1), nn.ReLU(inplace=True))

        # full-resolution branches
        self.branch1a = BlindSpotBranch(2, ch, num_blocks)
        self.branch1b = BlindSpotBranch(3, ch, num_blocks)

        # wavelet branch: one sub-network per Haar subband
        self.ll_branch = BlindSpotBranch(2, ch, sub_blocks)
        self.hf_branch = HighFrequencyBranches(ch, sub_blocks)

        self.tail = nn.Sequential(
            nn.Conv2d(3 * ch, ch, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch // 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch // 2, ch // 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch // 2, out_ch, kernel_size=1),
        )

    def forward(self, x):
        h, w = x.shape[-2:]
        if h % 2 or w % 2:
            x = F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")

        feat = self.head(x)
        a = self.branch1a(feat)
        b = self.branch1b(feat)

        ll, lh, hl, hh = haar_dwt(feat)
        ll = self.ll_branch(ll)
        lh, hl, hh = self.hf_branch(lh, hl, hh)
        wave = haar_idwt(ll, lh, hl, hh)

        out = self.tail(torch.cat([a, b, wave], dim=1))
        return out[:, :, :h, :w]

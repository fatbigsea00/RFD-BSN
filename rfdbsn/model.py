"""RFD-BSN: RPD + W-BSN + Fisher-Tippett loss, in the log-intensity domain."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rpd import RPD
from .wbsn import WBSN

EPS = 1e-6


def ft_nll(pred, target, num_looks=4.0):
    """Fisher-Tippett negative log-likelihood of the log-domain residual.

    pred and target are log-intensity images. With r = target - pred the loss
    is L * (exp(r) - r), averaged over pixels. The exponent is clipped at 4 to
    keep the exponential term bounded.
    """
    r = target - pred
    return num_looks * (torch.exp(torch.clamp(r, max=4.0)) - r).mean()


class RFDBSN(nn.Module):
    def __init__(self, base_ch=128, num_blocks=9,
                 window_size=40, patch_size=7, num_candidates=50, block_size=2):
        super().__init__()
        self.bsn = WBSN(1, 1, base_ch, num_blocks)
        self.rpd = RPD(window_size, patch_size, num_candidates, block_size)
        self.tile = 1536          # inference: one pass if H*W <= tile^2, tiled above
        self.tile_overlap = 96
        self.border = 32          # inference: reflected margin around the image

    def forward(self, noisy):
        """Training step. noisy: (B, 1, H, W) intensity in [0, 1].

        Returns the blind-spot prediction and its target, both in the log
        domain. The target is the RPD-resampled image that is fed to W-BSN.
        """
        target = self.rpd(torch.log(noisy.clamp(min=EPS)))
        pred = self._bsn(target, tiled=False)
        return pred, target

    @torch.no_grad()
    def denoise(self, noisy):
        """Inference: logarithm, one pass through W-BSN, exponential. No RPD."""
        h, w = noisy.shape[-2:]
        pad = min(self.border, h - 1, w - 1)
        x = F.pad(noisy, (pad, pad, pad, pad), mode="reflect") if pad > 0 else noisy
        out = self._bsn(torch.log(x.clamp(min=EPS)), tiled=True)
        out = torch.exp(out).clamp(min=EPS, max=1.0)
        return out[:, :, pad:pad + h, pad:pad + w]

    def _bsn(self, x, tiled):
        x = F.pad(x, (2, 2, 2, 2), mode="reflect")
        out = self._tiled_forward(x) if tiled else self.bsn(x)
        return out[:, :, 2:-2, 2:-2]

    def _tiled_forward(self, x):
        """Overlapping tiles blended with a linear feather for large images."""
        tile, overlap = self.tile, self.tile_overlap
        H, W = x.shape[-2:]
        if H * W <= tile * tile:
            return self.bsn(x)

        out = torch.zeros_like(x)
        weight = torch.zeros((1, 1, H, W), device=x.device, dtype=x.dtype)
        step = max(1, tile - overlap)
        for top in range(0, max(1, H - overlap), step):
            for left in range(0, max(1, W - overlap), step):
                b, r = min(top + tile, H), min(left + tile, W)
                t, l = max(0, b - tile), max(0, r - tile)
                win = self._feather(b - t, t > 0, b < H, x)[:, None] * self._feather(r - l, l > 0, r < W, x)[None, :]
                out[:, :, t:b, l:r] += self.bsn(x[:, :, t:b, l:r]) * win
                weight[:, :, t:b, l:r] += win
        return out / weight.clamp(min=1e-6)

    def _feather(self, n, ramp_start, ramp_end, ref):
        """1-D weight that ramps up on the sides shared with another tile."""
        v = torch.ones(n, device=ref.device, dtype=ref.dtype)
        r = min(self.tile_overlap, n // 2)
        if r < 1:
            return v
        ramp = torch.linspace(0.0, 1.0, r + 2, device=ref.device, dtype=ref.dtype)[1:-1]
        if ramp_start:
            v[:r] = torch.minimum(v[:r], ramp)
        if ramp_end:
            v[n - r:] = torch.minimum(v[n - r:], ramp.flip(0))
        return v

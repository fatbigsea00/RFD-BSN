"""Resolution-Preserving Decorrelation (RPD).

RPD replaces every pixel of a noisy image with the centre pixel of a similar
patch found in a local search window. The output keeps the input resolution,
while the spatial correlation of the noise is broken because neighbouring
output pixels come from different source positions.

RPD is used during training only. At inference the network processes the
original image directly.
"""

import math

import torch
import torch.nn.functional as F


class RPD:
    """Non-local resampling at full resolution.

    Args:
        window_size:    side of the square search window around each pixel.
        patch_size:     side of the patches compared inside the window.
        num_candidates: number of most similar patches kept per pixel (K).
        block_size:     pixels in a block_size x block_size block share the
                        same candidate rank, which keeps local structure
                        coherent.
        chunk:          the image is processed in chunk x chunk tiles to bound
                        memory. It does not change the result.
    """

    def __init__(self, window_size=40, patch_size=7, num_candidates=50, block_size=2, chunk=64):
        assert window_size % 2 == 0 and patch_size % 2 == 1, "window_size must be even and patch_size odd"
        self.window_size = window_size
        self.patch_size = patch_size
        self.num_candidates = num_candidates
        self.block_size = block_size
        self.chunk = chunk

    @torch.no_grad()
    def __call__(self, img):
        """img: (B, C, H, W) -> one resampled instance of the same shape."""
        return self.sample(self.build_bank(img))

    @torch.no_grad()
    def build_bank(self, img):
        """Candidate values for every pixel, (B, K, C, H, W), sorted by patch distance."""
        return torch.cat([self._build_bank_single(img[b:b + 1]) for b in range(img.shape[0])], dim=0)

    def _build_bank_single(self, img):
        _, c, h, w = img.shape
        ws, ps, k, blk = self.window_size, self.patch_size, self.num_candidates, self.chunk
        half_w, half_p = ws // 2, ps // 2

        # pad to a multiple of the chunk size, then by the search + patch radius
        pad_h, pad_w = (blk - h % blk) % blk, (blk - w % blk) % blk
        if pad_h or pad_w:
            img = F.pad(img, (0, pad_w, 0, pad_h), mode="reflect")
        hp, wp = img.shape[-2:]
        pad = half_w + half_p
        img_pad = F.pad(img, (pad, pad, pad, pad), mode="reflect")

        # patch vector and centre value at every position of the padded image
        patches = F.unfold(img_pad, kernel_size=ps).view(1, c * ps * ps, hp + ws, wp + ws)
        centres = img_pad[..., half_p:half_p + hp + ws, half_p:half_p + wp + ws]

        rows = []
        for top in range(0, hp, blk):
            row = []
            for left in range(0, wp, blk):
                ys = slice(top, top + blk + ws - 1)
                xs = slice(left, left + blk + ws - 1)
                sub = patches[..., ys, xs]

                # patches of all ws*ws window positions, for every pixel of the chunk
                cand = F.unfold(sub, kernel_size=ws).view(1, c * ps * ps, ws * ws, blk, blk)
                ref = sub[..., half_w:half_w + blk, half_w:half_w + blk].unsqueeze(2)
                dist = ((ref - cand) ** 2).sum(dim=1)
                idx = torch.topk(dist, k=min(k, ws * ws), dim=1, largest=False).indices

                # centre pixels of the K most similar patches
                vals = F.unfold(centres[..., ys, xs], kernel_size=ws).view(1, c, ws * ws, blk, blk)
                row.append(torch.gather(vals, 2, idx.unsqueeze(1).expand(-1, c, -1, -1, -1)))
            rows.append(torch.cat(row, dim=-1))

        bank = torch.cat(rows, dim=-2).permute(0, 2, 1, 3, 4)
        return bank[..., :h, :w]

    @torch.no_grad()
    def sample(self, bank):
        """Draw one rank per block uniformly at random and gather the candidates."""
        b, k, c, h, w = bank.shape
        bs = max(1, self.block_size)
        rank = torch.randint(0, k, (b, math.ceil(h / bs), math.ceil(w / bs)), device=bank.device)
        rank = rank.repeat_interleave(bs, dim=1).repeat_interleave(bs, dim=2)[:, :h, :w]
        index = rank.view(b, 1, 1, h, w).expand(-1, -1, c, -1, -1)
        return torch.gather(bank, 1, index).squeeze(1)

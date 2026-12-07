"""Train RFD-BSN on a folder of noisy sonar images.

Example:
    python train.py --data path/to/train_images --save checkpoints/rfdbsn.pth
"""

import argparse
import math
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from rfdbsn import RFDBSN, ft_nll
from rfdbsn.data import NoisyImageFolder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder of noisy training images")
    ap.add_argument("--save", default="checkpoints/rfdbsn.pth")
    ap.add_argument("--epochs", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr_min", type=float, default=5e-7)
    ap.add_argument("--warmup", type=int, default=200, help="linear warm-up iterations")
    ap.add_argument("--num_looks", type=float, default=4.0, help="L in the Fisher-Tippett loss")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = NoisyImageFolder(args.data, crop_size=args.crop)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    model = RFDBSN().to(device)
    print(f"training on {device}: {len(dataset)} images, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    total_iters = args.epochs * len(loader)
    min_ratio = args.lr_min / args.lr

    def lr_lambda(it):
        if it < args.warmup:
            return (it + 1) / args.warmup
        progress = min(1.0, (it - args.warmup) / max(1, total_iters - args.warmup))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    model.train()
    for epoch in range(1, args.epochs + 1):
        start, running = time.time(), 0.0
        for it, noisy in enumerate(loader):
            pred, target = model(noisy.to(device))
            loss = ft_nll(pred, target, args.num_looks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += loss.item()
            if it % 50 == 0:
                print(f"  epoch {epoch} iter {it}/{len(loader)}  loss {loss.item():.5f}  "
                      f"lr {optimizer.param_groups[0]['lr']:.2e}  {time.time() - start:.1f}s", flush=True)
        print(f"epoch {epoch}/{args.epochs}  loss {running / len(loader):.6f}", flush=True)

        if epoch % 5 == 0 or epoch == args.epochs:
            os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
            torch.save({"model": model.state_dict(), "epoch": epoch}, args.save)
            print(f"  saved {args.save}", flush=True)


if __name__ == "__main__":
    main()

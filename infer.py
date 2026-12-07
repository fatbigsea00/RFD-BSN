"""Despeckle a folder of sonar images with a trained RFD-BSN.

Example:
    python infer.py --ckpt checkpoints/rfdbsn.pth --input path/to/images --output results
"""

import argparse
import os

import numpy as np
import torch
from PIL import Image

from rfdbsn import RFDBSN
from rfdbsn.data import list_images, load_image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True, help="folder of noisy images")
    ap.add_argument("--output", required=True, help="folder for the despeckled images")
    ap.add_argument("--tile", type=int, default=1536,
                    help="images larger than tile x tile pixels are processed in overlapping tiles")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RFDBSN().to(device).eval()
    model.tile = args.tile
    state = torch.load(args.ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state["model"] if "model" in state else state)

    os.makedirs(args.output, exist_ok=True)
    files = list_images(args.input)
    print(f"{len(files)} images, running on {device}")
    for i, name in enumerate(files):
        noisy = torch.from_numpy(load_image(os.path.join(args.input, name)))[None, None].to(device)
        out = model.denoise(noisy)[0, 0].cpu().numpy()
        out = np.round(np.clip(out, 0.0, 1.0) * 255).astype(np.uint8)
        Image.fromarray(out).save(os.path.join(args.output, os.path.splitext(name)[0] + ".png"))
        print(f"[{i + 1}/{len(files)}] {name}", flush=True)


if __name__ == "__main__":
    main()

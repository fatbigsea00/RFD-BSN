"""Folder of noisy sonar images for self-supervised training."""

import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(folder):
    return sorted(f for f in os.listdir(folder) if os.path.splitext(f.lower())[1] in IMAGE_EXTENSIONS)


def load_image(path):
    """Single-channel intensity image in [0, 1], float32."""
    return np.array(Image.open(path).convert("L")).astype(np.float32) / 255.0


class NoisyImageFolder(Dataset):
    """Random crops with random horizontal flips and 90-degree rotations."""

    def __init__(self, folder, crop_size=256):
        self.folder = folder
        self.crop_size = crop_size
        self.files = list_images(folder)
        if not self.files:
            raise FileNotFoundError(f"no images found in {folder}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = load_image(os.path.join(self.folder, self.files[idx]))
        c = self.crop_size
        h, w = img.shape
        if h < c or w < c:
            img = np.pad(img, ((0, max(0, c - h)), (0, max(0, c - w))), mode="reflect")
            h, w = img.shape
        y = np.random.randint(0, h - c + 1)
        x = np.random.randint(0, w - c + 1)
        img = img[y:y + c, x:x + c]
        if np.random.rand() > 0.5:
            img = np.flip(img, 1)
        img = np.rot90(img, np.random.randint(0, 4)).copy()
        return torch.from_numpy(img).unsqueeze(0)

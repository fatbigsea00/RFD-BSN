# RFD-BSN

Training and inference code for RFD-BSN, a self-supervised blind-spot network for sonar image despeckling.

> **Note.** This repository currently provides the basic training and inference code of RFD-BSN and a few sample images from the AquaHuman dataset. The complete code and the full AquaHuman dataset will be released upon acceptance of the paper.

## Overview

RFD-BSN is trained on noisy sonar images only and works in the log-intensity domain. It has three components:

- **RPD** (`rfdbsn/rpd.py`): resolution-preserving decorrelation. Each pixel is replaced by the centre pixel of a similar patch from a local search window, which breaks the spatial correlation of speckle without downsampling. RPD is used during training only.
- **W-BSN** (`rfdbsn/wbsn.py`): a blind-spot network with two full-resolution branches and a Haar wavelet branch whose four subbands are processed by separate blind-spot sub-networks.
- **FT-NLL** (`rfdbsn/model.py`): a Fisher-Tippett negative log-likelihood loss between the blind-spot prediction and the resampled observation.

At inference the network takes the logarithm of the input image, runs one forward pass through W-BSN, and applies the exponential.

## Requirements

```
pip install -r requirements.txt
```

Python 3.8 or later and PyTorch 1.13 or later.

## Training

```
python train.py --data path/to/train_images --save checkpoints/rfdbsn.pth
```

`--data` is a folder of noisy images (PNG, JPG, BMP or TIFF), read as single-channel 8-bit intensity. No clean images are needed. The defaults are 128 epochs, batch size 4, 256 x 256 crops, and Adam with a 200-iteration warm-up to 2e-4 followed by cosine decay to 5e-7. Use `--seed` for a reproducible run.

## Inference

```
python infer.py --ckpt checkpoints/rfdbsn.pth --input path/to/images --output results
```

Each image is processed at full resolution in a single pass. Images larger than 1536 x 1536 pixels are processed in overlapping tiles (`--tile`).

## AquaHuman samples

`samples/AquaHuman` contains six frames of the AquaHuman dataset, a forward-looking sonar dataset of human targets recorded in a swimming pool with a Tritech Gemini 1200 imaging sonar.

- `images/`: noisy sonar frames (8-bit grayscale PNG).
- `labels/`: bounding boxes of the human targets in YOLO format, one line per target: `class x_center y_center width height`, normalised by the image size. There is a single class (`0`, human).

The samples can be used to try the code:

```
python train.py --data samples/AquaHuman/images --epochs 1 --crop 128 --save checkpoints/demo.pth
python infer.py --ckpt checkpoints/demo.pth --input samples/AquaHuman/images --output results/demo
```

This only checks that the pipeline runs. Six images and one epoch are not enough to train the network.

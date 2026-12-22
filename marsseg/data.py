"""AI4Mars loading for Curiosity (MSL) NavCam images.

The published labels already have the rover body and terrain beyond 30 m set to
255, so the separate mxy/ and rng-30m/ masks don't need to be applied again.
"""
import os
import random
import re
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from . import NUM_CLASSES

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def location(path):
    """(site, drive) parsed from a NavCam filename, e.g. ..._F0051606... -> (5, 1606)."""
    match = re.search(r"_F(\d{3})(\d{4})", Path(path).name)
    if not match:
        raise ValueError(f"No site/drive in filename: {path}")
    return int(match[1]), int(match[2])


def _pairs(root, label_dir, suffix):
    ncam = Path(root) / "msl" / "ncam"
    labels = sorted((ncam / "labels" / label_dir).glob("*.png"))
    if not labels:
        raise FileNotFoundError(f"No labels in {ncam / 'labels' / label_dir}. See README: Get the data.")
    pairs = [(ncam / "images" / "edr" / f"{p.stem.removesuffix(suffix)}.JPG", p) for p in labels]
    missing = [img for img, _ in pairs if not img.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} labels have no image, e.g. {missing[0]}")
    return pairs


def test_pairs(root, min_agree=3):
    return _pairs(root, f"test/masked-gold-min{min_agree}-100agree", "_merged")


def train_val_pairs(root, val_fraction=0.1, seed=42):
    """Split by rover site, and drop training images from the test set's locations.

    Neighboring frames look nearly identical, so a random split would leak.
    """
    test_locations = {location(label) for _, label in test_pairs(root)}
    by_site = defaultdict(list)
    for pair in _pairs(root, "train", ""):
        if location(pair[1]) not in test_locations:
            by_site[location(pair[1])[0]].append(pair)

    sites = sorted(by_site)
    random.Random(seed).shuffle(sites)
    target = val_fraction * sum(map(len, by_site.values()))
    val_sites, count = set(), 0
    for site in sites:  # take whole sites, skipping any that would overshoot badly
        if count < target and count + len(by_site[site]) <= 1.25 * target:
            val_sites.add(site)
            count += len(by_site[site])
    if not val_sites:
        raise ValueError("Could not build a validation split; increase val_fraction.")
    train = [p for s in sorted(by_site) if s not in val_sites for p in by_site[s]]
    val = [p for s in sorted(val_sites) for p in by_site[s]]
    return train, val


def class_weights(pairs, max_images=1000, seed=42):
    """Square-root inverse-frequency weights (mean 1), estimated from a sample of labels."""
    sample = random.Random(seed).sample(pairs, min(max_images, len(pairs)))
    counts = np.zeros(NUM_CLASSES)
    for _, label in sample:
        counts += np.bincount(load_label(label).ravel(), minlength=256)[:NUM_CLASSES]
    weights = 1.0 / np.sqrt(np.maximum(counts, 1) / max(counts.sum(), 1))
    weights[counts == 0] = 0  # class never seen in the sample
    return torch.tensor(weights / weights[counts > 0].mean(), dtype=torch.float32)


def load_label(path):
    with Image.open(path) as im:
        label = np.array(im)
    return label if label.ndim == 2 else label[..., 0]


def load_image(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))  # grayscale repeated to 3 channels


def to_tensor(image):
    x = (image.astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1))


class AI4Mars(Dataset):
    """mode: 'train' (augmented), 'val' (resized), or 'test' (label kept at full size)."""

    def __init__(self, pairs, image_size=512, mode="train"):
        if mode not in ("train", "val", "test"):
            raise ValueError(mode)
        self.pairs, self.mode = pairs, mode
        self.resize = A.Resize(image_size, image_size)
        self.augment = A.Compose([
            A.RandomResizedCrop(size=(image_size, image_size), scale=(0.5, 1.0), ratio=(0.9, 1.1)),
            A.HorizontalFlip(p=0.5),  # no vertical flips: the ground is always down
            A.RandomBrightnessContrast(0.25, 0.25, p=0.5),
            A.GaussNoise(std_range=(0.01, 0.04), per_channel=False, p=0.2),
            A.GaussianBlur(blur_limit=(3, 5), p=0.1),
        ])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        image, label = load_image(self.pairs[i][0]), load_label(self.pairs[i][1])
        if self.mode == "train":
            out = self.augment(image=image, mask=label)
            image, label = out["image"], out["mask"]
        elif self.mode == "val":
            out = self.resize(image=image, mask=label)
            image, label = out["image"], out["mask"]
        else:
            image = self.resize(image=image)["image"]
        return to_tensor(image), torch.from_numpy(label.astype(np.int64))


def collate_full_size(batch):
    """Stack images but keep labels as a list, since full-size labels may differ in shape."""
    images, labels = zip(*batch)
    return torch.stack(images), list(labels)

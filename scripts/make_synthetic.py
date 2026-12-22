"""Make a tiny fake dataset in the AI4Mars folder layout, to test the code without the download.

python scripts/make_synthetic.py data/synthetic
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

GRAY = np.array([110, 170, 70, 230])  # one brightness per class, so it's easy to learn


def make(root, sites=12, per_site=5, tests=4, size=256, seed=0):
    rng = np.random.default_rng(seed)
    ncam = Path(root) / "msl" / "ncam"
    train_dir = ncam / "labels" / "train"
    test_dirs = [ncam / "labels" / "test" / f"masked-gold-min{k}-100agree" for k in (1, 2, 3)]
    for d in (ncam / "images" / "edr", train_dir, *test_dirs):
        d.mkdir(parents=True, exist_ok=True)

    def sample(name, label_paths):
        label = np.zeros((size, size), np.uint8)
        label[:, size // 2:] = 1
        label[size * 2 // 3:] = 2
        y, x = rng.integers(size // 4, size * 3 // 4, 2)
        r = size // 8
        label[y - r:y + r, x - r:x + r] = 3
        image = np.clip(GRAY[label] + rng.normal(0, 8, label.shape), 0, 255).astype(np.uint8)
        label[: size // 5] = 255  # "sky"
        Image.fromarray(image).save(ncam / "images" / "edr" / f"{name}.JPG")
        for path in label_paths:
            Image.fromarray(label).save(path)

    for s in range(1, sites + 1):
        for k in range(per_site):
            name = f"NLA_{s:03d}{k:06d}EDR_F{s:03d}0000AUT_04096M1"
            sample(name, [train_dir / f"{name}.png"])
    for k in range(tests):  # test images share site 1, so the split must drop it from training
        name = f"NLA_9{k:08d}EDR_F0010000NCAM00348M1"
        sample(name, [d / f"{name}_merged.png" for d in test_dirs])


if __name__ == "__main__":
    make(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic")

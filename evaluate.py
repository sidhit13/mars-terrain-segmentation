"""Score a checkpoint at full label resolution.

python evaluate.py --checkpoint runs/unet_baseline/best.pt --split val
python evaluate.py --checkpoint runs/unet_baseline/best.pt --split test   # final results only
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from torch.nn.functional import interpolate
from torch.utils.data import DataLoader
from tqdm import tqdm

from marsseg import CLASSES, NUM_CLASSES
from marsseg.data import AI4Mars, collate_full_size, load_image, test_pairs, train_val_pairs
from marsseg.metrics import confusion_matrix, summarize
from marsseg.model import build_model, pick_device

COLORS = ["#c98b5a", "#4c78a8", "#f2cf5b", "#d62728"]  # soil, bedrock, sand, big rock


def save_overlay(path, image, label, pred):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    unlabeled = label >= NUM_CLASSES
    layers = [("Image", None), ("Label", np.ma.array(label, mask=unlabeled)), ("Prediction (labeled area)", np.ma.array(pred, mask=unlabeled))]
    for ax, (title, layer) in zip(axes, layers):
        ax.imshow(image)
        if layer is not None:
            ax.imshow(layer, cmap=ListedColormap(COLORS), vmin=0, vmax=NUM_CLASSES - 1, alpha=0.5, interpolation="nearest")
        ax.set_title(title); ax.axis("off")
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(COLORS, CLASSES)], loc="lower center", ncol=NUM_CLASSES)
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--min-agree", type=int, choices=[1, 2, 3], default=3, help="test only: experts who must agree")
    p.add_argument("--data-root", help="override the path saved in the checkpoint")
    p.add_argument("--overlays", type=int, default=8, help="number of example images to save")
    args = p.parse_args()

    device = pick_device()
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    root = args.data_root or cfg["data_root"]
    pairs = (test_pairs(root, args.min_agree) if args.split == "test"
             else train_val_pairs(root, cfg["val_fraction"], cfg["seed"])[1])
    loader = DataLoader(AI4Mars(pairs, cfg["image_size"], "test"), batch_size=cfg["batch_size"],
                        num_workers=cfg["num_workers"], collate_fn=collate_full_size)
    model = build_model(cfg["arch"], cfg["encoder"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tag = args.split if args.split == "val" else f"test_min{args.min_agree}"
    out = Path(args.checkpoint).parent / f"eval_{tag}"
    out.mkdir(exist_ok=True)
    wanted = set(np.linspace(0, len(pairs) - 1, min(args.overlays, len(pairs)), dtype=int).tolist())
    cm, i = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64), 0
    for images, labels in tqdm(loader, desc=tag):
        logits = model(images.to(device))
        for logit, label in zip(logits, labels):
            pred = interpolate(logit[None], size=label.shape, mode="bilinear", align_corners=False)[0].argmax(0)
            cm += confusion_matrix(pred, label.to(device))
            if i in wanted:
                save_overlay(out / f"{pairs[i][0].stem}.png", load_image(pairs[i][0]), label.numpy(), pred.cpu().numpy())
            i += 1

    result = {"checkpoint": args.checkpoint, "split": tag, "images": len(pairs), **summarize(cm), "confusion_matrix": cm.tolist()}
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(f"\n{'class':<10}{'IoU':>8}{'prec':>8}{'recall':>8}")
    for name, m in result["per_class"].items():
        print(f"{name:<10}" + "".join(f"{'-' if m[k] is None else m[k]:>8}" for k in ("iou", "precision", "recall")))
    print(f"mIoU {result['miou']} | pixel accuracy {result['pixel_accuracy']} | hazard-as-safe {result['hazard_as_safe']}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()

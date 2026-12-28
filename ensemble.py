"""Compare ways of combining two trained models, on the validation split only.

python ensemble.py --a runs/unet_baseline/best.pt --b runs/deeplabv3plus/best.pt

The test set is left out on purpose: choose a rule here first.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import interpolate
from torch.utils.data import DataLoader
from tqdm import tqdm

from marsseg import NUM_CLASSES
from marsseg.data import AI4Mars, train_val_pairs
from marsseg.metrics import summarize
from marsseg.model import build_model, pick_device

ROCK = 3


def combine(a, b):
    """Predictions for each rule, from two (batch, class, height, width) probability tensors."""
    mean = (a + b) / 2
    pred_a, pred_b = a.argmax(1), b.argmax(1)
    rock_a, rock_b = pred_a == ROCK, pred_b == ROCK
    ground_a, ground_mean = a[:, :ROCK].argmax(1), mean[:, :ROCK].argmax(1)  # best class other than rock
    return {
        "a_only": pred_a,
        "b_only": pred_b,
        "b_for_rocks": torch.where(rock_b, ROCK, ground_a),
        "either_says_rock": torch.where(rock_a | rock_b, ROCK, ground_mean),
        "both_say_rock": torch.where(rock_a & rock_b, ROCK, ground_mean),
        "average": mean.argmax(1),
    }


def count(preds, labels):
    """One confusion matrix per image and rule: {rule: (batch, class, class) array}.

    Packs the label and every rule's prediction into one number per pixel, so a single count covers them all.
    """
    n, k, batch = NUM_CLASSES, len(preds), len(labels)
    code = torch.arange(batch, device=labels.device)[:, None, None] * n + labels
    for pred in preds.values():
        code = code * n + pred
    joint = torch.bincount(code[labels < n], minlength=batch * n ** (k + 1)).cpu().numpy()
    joint = joint.reshape(batch, n, *[n] * k)
    return {name: joint.sum(axis=tuple(2 + j for j in range(k) if j != i)) for i, name in enumerate(preds)}


def load(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ckpt["config"]["arch"], ckpt["config"]["encoder"]).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), ckpt["config"]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True, help="checkpoint of the first model")
    p.add_argument("--b", required=True, help="checkpoint of the second model")
    p.add_argument("--data-root", help="override the path saved in the checkpoint")
    p.add_argument("--limit", type=int, help="use only N images, spread evenly (debugging)")
    p.add_argument("--out", default="runs/ensemble")
    args = p.parse_args()

    device = pick_device()
    (model_a, cfg), (model_b, cfg_b) = load(args.a, device), load(args.b, device)
    for key in ("val_fraction", "seed", "image_size"):
        if cfg[key] != cfg_b[key]:
            raise SystemExit(f"The models used different settings for {key}.")
    pairs = train_val_pairs(args.data_root or cfg["data_root"], cfg["val_fraction"], cfg["seed"])[1]
    if args.limit:
        pairs = [pairs[i] for i in np.linspace(0, len(pairs) - 1, min(args.limit, len(pairs)), dtype=int)]
    loader = DataLoader(AI4Mars(pairs, cfg["image_size"], "test"), batch_size=8, num_workers=4)

    per_image = {}
    for images, labels in tqdm(loader, desc="val"):
        images, labels = images.to(device), labels.to(device)
        probs = [interpolate(m(images), size=labels.shape[1:], mode="bilinear", align_corners=False).softmax(1)
                 for m in (model_a, model_b)]
        for name, cms in count(combine(*probs), labels).items():
            per_image.setdefault(name, []).extend(cms)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {name: summarize(np.sum(cms, axis=0)) for name, cms in per_image.items()}
    (out / "metrics.json").write_text(json.dumps({"a": args.a, "b": args.b, "split": "val", "images": len(pairs), "rules": results}, indent=2))
    np.savez_compressed(out / "per_image.npz", names=[p[1].stem for p in pairs], **{k: np.stack(v) for k, v in per_image.items()})

    print(f"\n{'rule':<18}{'mIoU':>8}{'rock IoU':>10}{'rock prec':>11}{'rock recall':>13}{'hazard-as-safe':>16}")
    for name, m in results.items():
        rock = m["per_class"]["big_rock"]
        print(f"{name:<18}{m['miou']:>8}{rock['iou']:>10}{rock['precision']:>11}{rock['recall']:>13}{m['hazard_as_safe']:>16}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()

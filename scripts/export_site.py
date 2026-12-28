"""Export example photos and predictions for the website in site/.

python scripts/export_site.py --unet runs/unet_baseline/best.pt --deeplab runs/deeplabv3plus/best.pt

All examples come from the validation split. Predictions are hidden on the rover, the sky and terrain beyond 30 m,
because the models were never trained there.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import interpolate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ensemble import combine, load
from marsseg import HAZARDS, NUM_CLASSES
from marsseg.data import AI4Mars, load_label, location
from marsseg.model import pick_device

COLORS = ["#2aa198", "#5b5bd6", "#d9a400", "#c8102e"]  # soil, bedrock, sand, big rock. Checked for color blindness.
SIZE = 1024
EXAMPLES = {  # file name: caption
    "ledge": ("Ledge above sand", "NLB_490975284EDR_F0482518NCAM00287M1"),
    "boulder": ("Boulders in sand", "NLB_463723277EDR_F0411642NCAM00290M1"),
    "lone-rock": ("Lone rock on bedrock", "NLB_432655769EDR_F0160148NCAM00395M1"),
    "rover-deck": ("Sand beside the rover", "NLB_451648834EDR_F0311330NCAM06753M1"),
    "patchwork": ("Mixed ground", "NLB_484314503EDR_F0471202NCAM00259M1"),
    "drift": ("Sand drift", "NLB_483340393EDR_F0470522NCAM00253M1"),
    "slabs": ("Missed: large slab", "NLB_486003243EDR_F0481570NCAM00353M1"),
    "rubble": ("Missed: small outcrop", "NLB_462573020EDR_F0410000NCAM00270M1"),
}


def rgba(classes, visible):
    """Transparent image with one solid color per class."""
    palette = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] + [255] for c in COLORS], np.uint8)
    out = np.zeros((*classes.shape, 4), np.uint8)
    out[visible] = palette[classes[visible]]
    return Image.fromarray(out)


def save_layer(image, path):
    image.resize((SIZE, SIZE), Image.NEAREST).save(path, lossless=True, quality=60, method=3)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--unet", required=True)
    p.add_argument("--deeplab", required=True)
    p.add_argument("--data-root", default="data/ai4mars-dataset-merged-0.6")
    p.add_argument("--out", default="site/examples")
    args = p.parse_args()

    ncam = Path(args.data_root) / "msl" / "ncam"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    (unet, cfg), (deeplab, _) = load(args.unet, device), load(args.deeplab, device)

    manifest, pool = [], ThreadPoolExecutor(4)
    jobs = []
    for slug, (caption, name) in EXAMPLES.items():
        photo, label_path = ncam / "images/edr" / f"{name}.JPG", ncam / "labels/train" / f"{name}.png"
        label = load_label(label_path)
        x = AI4Mars([(photo, label_path)], cfg["image_size"], "test")[0][0][None].to(device)
        probs = [interpolate(m(x), size=label.shape, mode="bilinear", align_corners=False).softmax(1) for m in (unet, deeplab)]
        rules = {k: v[0].cpu().numpy() for k, v in combine(*probs).items()}
        preds = {"unet": rules["a_only"], "deeplab": rules["b_only"], "safety": rules["either_says_rock"]}

        hidden = np.zeros(label.shape, bool)
        for folder, code in (("mxy", "MXY"), ("rng-30m", "RNG")):
            hidden |= np.array(Image.open(ncam / "images" / folder / f"{name.replace('EDR', code)}.png")) > 0

        # NavCam frames are dark, so stretch the brightness for display only.
        gray = np.array(Image.open(photo).convert("L")).astype(float)
        low, high = np.percentile(gray, [0.5, 99.5])
        shown = np.clip((gray - low) / max(high - low, 1), 0, 1) ** 0.8 * 255
        shown = Image.fromarray(shown.astype(np.uint8))
        shown.resize((SIZE, SIZE), Image.LANCZOS).save(out / f"{slug}.webp", quality=78, method=4)
        shown.resize((192, 192), Image.LANCZOS).save(out / f"{slug}-thumb.webp", quality=70, method=4)

        labeled = label < NUM_CLASSES
        hazard = np.isin(label, HAZARDS)
        jobs.append(pool.submit(save_layer, rgba(label, labeled), out / f"{slug}-labels.webp"))
        scores = {}
        for key, pred in preds.items():
            missed = hazard & ~np.isin(pred, HAZARDS)
            jobs.append(pool.submit(save_layer, rgba(pred, ~hidden), out / f"{slug}-{key}.webp"))
            jobs.append(pool.submit(save_layer, rgba(np.full(label.shape, 3), missed), out / f"{slug}-{key}-missed.webp"))
            scores[key] = {"match": round(float((pred == label)[labeled].mean()), 3),
                           "missed": round(float(missed.sum() / hazard.sum()), 3) if hazard.any() else None}
        manifest.append({"slug": slug, "caption": caption, "file": name, "site": location(name)[0],
                         "hazard_share": round(float(hazard.sum() / labeled.sum()), 3), "scores": scores})
        print(slug, name, scores)
    for job in jobs:
        job.result()
    (out / "examples.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()

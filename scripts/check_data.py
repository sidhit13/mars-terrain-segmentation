"""Open every image/label pair, check its format, and report class balance.

python scripts/check_data.py
"""
import argparse
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from marsseg import CLASSES, IGNORE_INDEX, NUM_CLASSES
from marsseg.data import load_label, test_pairs, train_val_pairs


def check(pair):
    image_path, label_path = pair
    try:
        with Image.open(image_path) as im:
            im.load()
            size = im.size
        label = load_label(label_path)
    except Exception as e:
        return f"{label_path.name}: {e}", None, None
    counts = np.bincount(label.ravel(), minlength=256)
    bad = [v for v in np.flatnonzero(counts) if v >= NUM_CLASSES and v != IGNORE_INDEX]
    problem = None
    if bad:
        problem = f"{label_path.name}: unexpected label values {bad}"
    elif size != label.shape[::-1]:
        problem = f"{label_path.name}: image {size} but label {label.shape[::-1]}"
    return problem, size, counts[:NUM_CLASSES]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/ai4mars-dataset-merged-0.6")
    args = p.parse_args()
    train, val = train_val_pairs(args.data_root)
    splits = {"train": train, "val": val, **{f"test_min{k}": test_pairs(args.data_root, k) for k in (1, 2, 3)}}
    problems = []
    print(f"{'split':<11}{'images':>7}{'blank':>7}{'labeled':>9}" + "".join(f"{c:>10}" for c in CLASSES) + f"{'has rock':>10}")
    with ProcessPoolExecutor(min(8, max(1, (os.cpu_count() or 2) - 2))) as pool:
        for name, pairs in splits.items():
            total, blank, rocks, pixels, sizes = np.zeros(NUM_CLASSES), 0, 0, 0, Counter()
            for problem, size, counts in pool.map(check, pairs, chunksize=64):
                if problem:
                    problems.append(problem)
                if counts is None:
                    continue
                total += counts
                blank += counts.sum() == 0
                rocks += counts[3] > 0
                pixels += size[0] * size[1]
                sizes[size] += 1
            share = total / max(total.sum(), 1)
            print(f"{name:<11}{len(pairs):>7}{blank:>7}{total.sum() / max(pixels, 1):>9.1%}"
                  + "".join(f"{s:>10.2%}" for s in share) + f"{rocks:>10}   sizes {dict(sizes)}")
    print(f"\n{len(problems)} problems")
    print("\n".join(problems[:20]))
    sys.exit(bool(problems))


if __name__ == "__main__":
    main()

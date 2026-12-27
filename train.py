"""Train a segmentation model.  python train.py --config configs/unet_baseline.yaml"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from marsseg import NUM_CLASSES
from marsseg.data import AI4Mars, class_weights, train_val_pairs
from marsseg.metrics import confusion_matrix, summarize
from marsseg.model import SegLoss, build_model, pick_device


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    p.add_argument("--limit", type=int, help="use only N train and N val images (debugging)")
    p.add_argument("--resume", action="store_true", help="continue from this run's last.pt")
    p.add_argument("--max-hours", type=float, help="stop after the last epoch that fits in this time; resume later")
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    for item in args.set:
        key, _, value = item.partition("=")
        if key not in cfg:
            p.error(f"unknown config key: {key}")
        cfg[key] = yaml.safe_load(value)
    return args, cfg


def save(obj, path):
    """Write to a temporary file first, so an interruption can't corrupt the checkpoint."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for images, labels in loader:
        cm += confusion_matrix(model(images.to(device)).argmax(1), labels.to(device))
    return summarize(cm)


def main():
    began = time.time()
    args, cfg = parse_args()
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    device = pick_device()
    use_amp = device.type == "cuda"

    train_pairs, val_pairs = train_val_pairs(cfg["data_root"], cfg["val_fraction"], cfg["seed"])
    if args.limit:
        train_pairs = random.sample(train_pairs, min(args.limit, len(train_pairs)))
        val_pairs = random.sample(val_pairs, min(args.limit, len(val_pairs)))
    print(f"{device} | {len(train_pairs)} train, {len(val_pairs)} val images")

    common = dict(batch_size=cfg["batch_size"], num_workers=cfg["num_workers"],
                  pin_memory=use_amp, persistent_workers=cfg["num_workers"] > 0)
    # drop_last: BatchNorm in DeepLabV3+ fails on a final batch of one image.
    train_loader = DataLoader(AI4Mars(train_pairs, cfg["image_size"], "train"), shuffle=True, drop_last=True, **common)
    val_loader = DataLoader(AI4Mars(val_pairs, cfg["image_size"], "val"), **common)
    if not len(train_loader):
        raise SystemExit("Fewer training images than batch_size.")

    run = Path("runs") / cfg["name"]
    last = run / "last.pt"
    if last.exists() and not args.resume:
        raise SystemExit(f"{run} already has a run. Use --resume, or --set name=NEW_NAME.")
    run.mkdir(parents=True, exist_ok=True)

    weights = class_weights(train_pairs).to(device) if cfg["class_weights"] else None
    if weights is not None:
        print("class weights:", [round(w, 2) for w in weights.tolist()])
    state = torch.load(last, map_location=device, weights_only=True) if args.resume else None
    model = build_model(cfg["arch"], cfg["encoder"], None if state else cfg["encoder_weights"]).to(device)
    criterion = SegLoss(weights, cfg["dice_weight"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg["epochs"] * len(train_loader))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start, best = 0, -1.0
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if state["scaler"]:  # empty if the last session ran without a GPU
            scaler.load_state_dict(state["scaler"])
        start, best = state["epoch"], state["best"]
        torch.manual_seed(cfg["seed"] + start)  # otherwise a resumed run replays epoch 1's shuffling

    slowest = 0.0
    for epoch in range(start + 1, cfg["epochs"] + 1):
        epoch_began = time.time()
        model.train()
        total = 0.0
        for images, labels in tqdm(train_loader, desc=f"epoch {epoch}/{cfg['epochs']}", leave=False):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                logits = model(images)
            loss = criterion(logits.float(), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item()

        val = validate(model, val_loader, device)
        record = {"epoch": epoch, "train_loss": round(total / len(train_loader), 4), "val": val}
        with open(run / "history.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"epoch {epoch}: loss {record['train_loss']}  val mIoU {val['miou']}  hazard-as-safe {val['hazard_as_safe']}")

        improved = (val["miou"] or 0.0) > best
        best = max(best, val["miou"] or 0.0)
        if improved:
            save({"model": model.state_dict(), "config": cfg, "epoch": epoch, "val": val}, run / "best.pt")
        save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
              "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
              "epoch": epoch, "best": best, "config": cfg}, last)

        slowest = max(slowest, time.time() - epoch_began)
        elapsed = time.time() - began
        if args.max_hours and epoch < cfg["epochs"] and elapsed + 1.1 * slowest > args.max_hours * 3600:
            print(f"stopping after epoch {epoch}: the next one may not fit in {args.max_hours} hours. Use --resume to continue.")
            break
    print(f"best val mIoU {best} -> {run / 'best.pt'}")


if __name__ == "__main__":
    main()

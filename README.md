# Mars Terrain Segmentation

Classifies Curiosity NavCam images into **soil, bedrock, sand, and big rock** using NASA/JPL's public
[AI4Mars dataset](https://zenodo.org/records/15995036), and measures how often hazards are mistaken for safe ground.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the tests with `python -m pytest -q`.

## Get the data

```bash
python scripts/download_data.py
python scripts/check_data.py
```

This fetches only the Curiosity NavCam part (about 6 GB) of the 16.2 GB archive and verifies every file. Rerun it to
resume an interrupted download. The checker opens every image and label, and prints the class balance.

## Train

```bash
python train.py --config configs/unet_baseline.yaml --limit 64 --set name=debug epochs=2   # quick check
python train.py --config configs/unet_baseline.yaml
python train.py --config configs/deeplabv3plus.yaml
```

Use a CUDA GPU (Colab, Kaggle) for full runs. `--resume` continues an interrupted run, and `--set key=value`
overrides any config value. Results go to `runs/<name>/`. The first run downloads ImageNet weights.

## Evaluate

```bash
python evaluate.py --checkpoint runs/unet_baseline/best.pt --split val
python evaluate.py --checkpoint runs/unet_baseline/best.pt --split test
```

This writes `metrics.json` and example overlays. Make all design decisions on `val`; use `test` only for final results.

**Hazard-as-safe** is the share of true sand and big-rock pixels predicted as soil or bedrock. Lower is better.

## Design notes

- **Split by location.** Neighboring frames look nearly identical, so validation uses whole rover sites that never
  appear in training. Training also excludes images from any site/drive in the expert test set (466 images).
- **Unlabeled pixels (255)** are excluded from loss and metrics. The published labels already mask the rover and
  terrain beyond 30 m.
- **Test labels** default to `min3`: only pixels where all three experts agree. These are the clearest pixels, so
  scores on `min1` and `min2` are worth reporting too (`--min-agree`).

## Results

| Model | mIoU (test) | Big-rock recall | Hazard-as-safe |
|---|---|---|---|
| U-Net + ResNet-34 | TBD | TBD | TBD |
| DeepLabV3+ + ResNet-50 | TBD | TBD | TBD |

## Roadmap

- [ ] SegFormer comparison
- [ ] Oversampling images with big rocks
- [ ] Confidence calibration
- [ ] Test on Opportunity and Spirit without retraining
- [ ] Terrain cost map + A* path planning
- [ ] ONNX export and web demo

## Credit

Swan et al., *AI4MARS: A Dataset for Terrain-Aware Autonomous Driving on Mars*, CVPR Workshops 2021. Dataset
licensed CC BY 4.0. This is an independent project, not affiliated with NASA or JPL.

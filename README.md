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

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sidhit13/mars-terrain-segmentation/blob/main/notebooks/train_colab.ipynb)

Use a CUDA GPU for full runs. The Colab notebook above does this and saves results to your Google Drive.
For Kaggle, import [notebooks/train_kaggle.ipynb](notebooks/train_kaggle.ipynb). `--resume` continues an interrupted run, and `--set key=value`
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
  scores on `min1` are reported too (`--min-agree 1`).

## Limitations

Big rocks are rare: 0.76% of labeled training pixels. The expert test set has very few of them, so its big-rock scores
(and mIoU, which averages them in) are unreliable. Validation is the main evidence for big-rock performance, though its
labels are crowdsourced.

| Split | Images | Images with big rock | Big-rock share of labeled pixels |
|---|---|---|---|
| Train | 13,957 | 1,820 | 0.76% |
| Validation | 1,641 | 368 | 2.34% |
| Test, min1 | 322 | 53 | 0.20% |
| Test, min3 | 322 | 5 | 0.07% |

## Results

| Model | mIoU (val) | Big-rock recall (val) | Hazard-as-safe (val) | mIoU (test min3 / min1) |
|---|---|---|---|---|
| U-Net + ResNet-34, plain loss | 0.845 | 0.748 | 0.087 | **0.856** / **0.675** |
| U-Net + ResNet-34, weighted loss | 0.853 | 0.795 | 0.081 | 0.805 / 0.667 |
| DeepLabV3+ + ResNet-50, weighted loss | **0.861** | **0.816** | **0.073** | 0.819 / 0.669 |

DeepLabV3+ was best on validation, but that lead did not carry over to the expert-labeled test set, where the plain
U-Net was slightly ahead on mIoU.

### Final test

Run once, after all training and model choices were finished. `min3` keeps only pixels where all three experts agree;
`min1` also keeps pixels labeled by a single expert, so it covers more pixels but is less certain.

| Test set | Model | Soil IoU | Bedrock IoU | Sand IoU | Big-rock IoU | Big-rock precision | Big-rock recall | Hazard-as-safe |
|---|---|---|---|---|---|---|---|---|
| min3 | U-Net, plain | 0.985 | 0.934 | 0.963 | 0.542 | 0.548 | 0.981 | 0.033 |
| min3 | U-Net, weighted | 0.981 | 0.927 | 0.952 | 0.361 | 0.361 | 0.996 | 0.036 |
| min3 | DeepLabV3+, weighted | 0.984 | 0.931 | 0.957 | 0.402 | 0.402 | 1.000 | 0.035 |
| min1 | U-Net, plain | 0.918 | 0.810 | 0.851 | 0.122 | 0.140 | 0.487 | 0.127 |
| min1 | U-Net, weighted | 0.909 | 0.799 | 0.841 | 0.117 | 0.127 | 0.599 | 0.128 |
| min1 | DeepLabV3+, weighted | 0.914 | 0.800 | 0.843 | 0.117 | 0.130 | 0.558 | 0.130 |

- On soil, bedrock and sand, the three models are within about 0.01 IoU of each other.
- Most of the U-Net's `min3` lead comes from big rock, which appears in only 5 of those images.
- On `min1`, the weighted loss found more big-rock pixels, as on validation, but with slightly more false alarms.
- Big rock is still the main weakness: on `min1`, only 13-14% of pixels predicted as big rock were labeled big rock.

### Combining models

Follow-up experiment, run after the final test and scored on validation only. Each rule combines the plain U-Net and
DeepLabV3+ pixel by pixel.

| Rule | mIoU | Big-rock precision | Big-rock recall | Hazard-as-safe |
|---|---|---|---|---|
| U-Net alone | 0.845 | 0.813 | 0.748 | 0.087 |
| DeepLabV3+ alone | 0.861 | 0.807 | 0.816 | 0.073 |
| DeepLabV3+ for rocks, U-Net elsewhere | 0.857 | 0.807 | 0.816 | 0.077 |
| Rock only if both say so | 0.856 | **0.895** | 0.704 | 0.087 |
| Rock if either says so | 0.860 | 0.751 | **0.859** | **0.063** |
| Average the probabilities | **0.867** | 0.833 | 0.803 | 0.072 |

Averaging gives the best mIoU. For navigation, "rock if either says so" makes the fewest dangerous mistakes, at the cost
of more false alarms. Both need about twice the compute of a single model. None of these rules has been run on the
expert test set.

```bash
python ensemble.py --a runs/unet_baseline/best.pt --b runs/deeplabv3plus/best.pt
```

### Validation details

U-Net baseline by class (validation, 30 epochs, plain cross-entropy):

| Class | IoU | Precision | Recall |
|---|---|---|---|
| Soil | 0.925 | 0.958 | 0.964 |
| Bedrock | 0.923 | 0.960 | 0.961 |
| Sand | 0.894 | 0.950 | 0.938 |
| Big rock | 0.638 | 0.813 | 0.748 |

Pixel accuracy is 95.5%, but it hides the main weakness: the model misses about a quarter of big-rock pixels.

DeepLabV3+ by class (validation, 30 epochs, class-weighted cross-entropy + Dice):

| Class | IoU | Precision | Recall |
|---|---|---|---|
| Soil | 0.930 | 0.959 | 0.968 |
| Bedrock | 0.929 | 0.967 | 0.960 |
| Sand | 0.902 | 0.953 | 0.943 |
| Big rock | 0.683 | 0.807 | 0.816 |

U-Net with weighted loss by class (validation, 30 epochs, class-weighted cross-entropy + Dice):

| Class | IoU | Precision | Recall |
|---|---|---|---|
| Soil | 0.928 | 0.961 | 0.965 |
| Bedrock | 0.930 | 0.963 | 0.964 |
| Sand | 0.893 | 0.952 | 0.936 |
| Big rock | 0.663 | 0.799 | 0.795 |

**What helped on validation:** DeepLabV3+ misses 18% of big-rock pixels, down from 25% for the baseline, and its hazard-as-safe rate
is about 16% lower. Changing only the loss raised U-Net's big-rock recall from 0.748 to 0.795, and switching to
DeepLabV3+ raised it to 0.816. Hazard-as-safe varied by up to 0.01 between the weighted U-Net's last four epochs, so
small differences there may be noise.

All scores use the checkpoint with the best validation mIoU. Validation was also used to pick the best epoch, so these scores may be slightly optimistic. Each result is from a
single training run.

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

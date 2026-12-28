import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parents[1] / "scripts")]
from make_synthetic import make
from marsseg import data
from marsseg.metrics import confusion_matrix, summarize
from marsseg.model import SegLoss


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    path = tmp_path_factory.mktemp("ai4mars")
    make(path)
    return path


def test_location():
    assert data.location("NLA_409036068EDR_F0051606NCAM00348M1_merged.png") == (5, 1606)


def test_split_does_not_leak(root):
    train, val = data.train_val_pairs(root, 0.2)
    train_sites = {data.location(p)[0] for _, p in train}
    val_sites = {data.location(p)[0] for _, p in val}
    test_locations = {data.location(p) for _, p in data.test_pairs(root)}
    assert train and val and not train_sites & val_sites
    assert not test_locations & {data.location(p) for _, p in train + val}
    assert data.train_val_pairs(root, 0.2) == (train, val)


@pytest.mark.parametrize("mode,label_size", [("train", 128), ("val", 128), ("test", 256)])
def test_dataset(root, mode, label_size):
    image, label = data.AI4Mars(data.test_pairs(root), 128, mode)[0]
    assert image.shape == (3, 128, 128) and label.shape == (label_size, label_size)
    assert set(label.unique().tolist()) <= {0, 1, 2, 3, 255}  # no blended label values


def test_rare_class_gets_largest_weight(root):
    assert data.class_weights(data.test_pairs(root)).argmax() == 3


def test_metrics_by_hand():
    target = torch.tensor([0, 0, 1, 2, 2, 3, 255])
    pred = torch.tensor([0, 1, 1, 2, 0, 3, 3])
    m = summarize(confusion_matrix(pred, target))
    assert m["pixel_accuracy"] == pytest.approx(4 / 6, abs=1e-4)
    assert m["per_class"]["soil"]["iou"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["hazard_as_safe"] == pytest.approx(1 / 3, abs=1e-4)  # one sand pixel called soil
    assert m["hazard_as_safe_by_class"] == {"sand": 0.5, "big_rock": 0.0}


def test_absent_class_is_left_out():
    m = summarize(np.diag([5, 5, 5, 0]))
    assert m["miou"] == 1.0 and m["per_class"]["big_rock"]["iou"] is None


@pytest.mark.parametrize("weights", [None, torch.tensor([1.0, 2.0, 3.0, 4.0])])
def test_loss(weights):
    logits = torch.randn(2, 4, 8, 8, requires_grad=True)
    target = torch.randint(0, 4, (2, 8, 8))
    target[0, :4] = 255
    expected = torch.nn.functional.cross_entropy(logits, target, weights, ignore_index=255)
    assert torch.isclose(SegLoss(weights)(logits, target), expected)
    empty = SegLoss(weights, 1.0)(logits, torch.full_like(target, 255))
    empty.backward()
    assert empty == 0 and logits.grad.isfinite().all()


def test_ensemble_rules():
    from ensemble import combine
    # Four pixels: both say rock, only a, only b, neither.
    a = torch.tensor([[.1, .2, .1, .6], [.1, .3, .1, .5], [.5, .1, .1, .3], [.6, .2, .1, .1]]).T[None, :, None]
    b = torch.tensor([[.2, .1, .1, .6], [.1, .7, .1, .1], [.1, .2, .1, .6], [.5, .3, .1, .1]]).T[None, :, None]
    got = {k: v.flatten().tolist() for k, v in combine(a, b).items()}
    assert got == {"a_only": [3, 3, 0, 0], "b_only": [3, 1, 3, 0], "b_for_rocks": [3, 1, 3, 0],
                   "either_says_rock": [3, 3, 3, 0], "both_say_rock": [3, 1, 0, 0], "average": [3, 1, 3, 0]}


def test_ensemble_counting_matches_plain_confusion_matrix():
    from ensemble import count
    labels = torch.randint(0, 5, (3, 16, 16))
    labels[labels == 4] = 255
    preds = {name: torch.randint(0, 4, (3, 16, 16)) for name in "xyz"}
    counts = count(preds, labels)
    for name, pred in preds.items():
        for i in range(3):
            assert (counts[name][i] == confusion_matrix(pred[i], labels[i])).all()

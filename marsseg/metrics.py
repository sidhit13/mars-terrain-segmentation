import numpy as np
import torch

from . import CLASSES, HAZARDS, NUM_CLASSES


def confusion_matrix(pred, target):
    """Rows = true class, columns = predicted class. Unlabeled pixels are skipped."""
    valid = target < NUM_CLASSES
    index = target[valid] * NUM_CLASSES + pred[valid]
    return torch.bincount(index, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES).cpu().numpy()


def _ratio(a, b):
    return np.divide(a, b, out=np.full(np.shape(a), np.nan, dtype=float), where=np.asarray(b) > 0)


def summarize(cm):
    """Metrics from a confusion matrix. Classes absent from the labels are None and left out of mIoU."""
    cm = np.asarray(cm, dtype=float)
    tp, true, predicted = np.diag(cm), cm.sum(1), cm.sum(0)
    iou = np.where(true > 0, _ratio(tp, true + predicted - tp), np.nan)
    recall, precision = _ratio(tp, true), _ratio(tp, predicted)

    hazards = list(HAZARDS)
    safe = [c for c in range(NUM_CLASSES) if c not in HAZARDS]
    missed = cm[np.ix_(hazards, safe)].sum(1)
    clean = lambda v: None if np.isnan(v) else round(float(v), 4)
    return {
        "miou": clean(np.nanmean(iou)) if true.any() else None,
        "pixel_accuracy": clean(_ratio(tp.sum(), cm.sum())),
        # Share of true hazard pixels the model calls soil or bedrock. Lower is better.
        "hazard_as_safe": clean(_ratio(missed.sum(), true[hazards].sum())),
        "hazard_as_safe_by_class": {CLASSES[h]: clean(_ratio(m, true[h])) for h, m in zip(hazards, missed)},
        "per_class": {
            name: {"iou": clean(iou[i]), "precision": clean(precision[i]),
                   "recall": clean(recall[i]), "pixels": int(true[i])}
            for i, name in enumerate(CLASSES)
        },
    }

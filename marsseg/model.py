import segmentation_models_pytorch as smp
import torch
from torch import nn

from . import IGNORE_INDEX, NUM_CLASSES


def build_model(arch, encoder, encoder_weights=None):
    return smp.create_model(arch, encoder_name=encoder, encoder_weights=encoder_weights,
                            in_channels=3, classes=NUM_CLASSES)


class SegLoss(nn.Module):
    """Cross-entropy (optionally class-weighted) + dice_weight * Dice. Ignores 255."""

    def __init__(self, weights=None, dice_weight=0.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weights, ignore_index=IGNORE_INDEX, reduction="none")
        self.dice = smp.losses.DiceLoss("multiclass", ignore_index=IGNORE_INDEX)
        self.dice_weight = dice_weight

    def forward(self, logits, target):
        valid = target != IGNORE_INDEX
        # Normalize by hand so a batch with no labeled pixels gives 0, not NaN.
        norm = valid.sum() if self.ce.weight is None else self.ce.weight[target[valid]].sum()
        loss = self.ce(logits, target).sum() / norm.clamp(min=1e-6)
        if self.dice_weight and valid.any():
            loss = loss + self.dice_weight * self.dice(logits, target)
        return loss


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")

import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepSupervisionTverskyCE(nn.Module):
    """
    Main loss = weighted CE + class-weighted Tversky.
    Auxiliary decoder heads receive smaller losses.

    Tversky alpha controls FP penalty and beta controls FN penalty.
    beta > alpha gives false negatives a moderately higher penalty.
    Absent tumour classes remain in the Tversky calculation, so false
    positive predictions for absent classes are still penalized.
    """
    def __init__(
        self,
        ce_class_weights=(0.35, 1.0, 1.5, 1.25),
        tversky_class_weights=(1.0, 1.5, 1.0),
        alpha=0.40,
        beta=0.60,
        smooth=1e-5,
        aux_half_weight=0.30,
        aux_quarter_weight=0.15,
    ):
        super().__init__()
        self.register_buffer(
            "ce_class_weights", torch.tensor(ce_class_weights, dtype=torch.float32)
        )
        self.register_buffer(
            "tversky_class_weights",
            torch.tensor(tversky_class_weights, dtype=torch.float32)
        )
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
        self.aux_half_weight = aux_half_weight
        self.aux_quarter_weight = aux_quarter_weight

    def _single_loss(self, logits, targets):
        # Keep loss calculations in FP32 under autocast.
        logits = logits.float()
        ce = F.cross_entropy(
            logits, targets,
            weight=self.ce_class_weights.to(device=logits.device)
        )

        probs = torch.softmax(logits, dim=1)[:, 1:]
        one_hot = F.one_hot(
            targets, num_classes=logits.shape[1]
        ).permute(0, 4, 1, 2, 3).float()[:, 1:]

        dims = (0, 2, 3, 4)
        tp = (probs * one_hot).sum(dims)
        fp = (probs * (1.0 - one_hot)).sum(dims)
        fn = ((1.0 - probs) * one_hot).sum(dims)

        tversky = (tp + self.smooth) / (
            tp + self.alpha * fp + self.beta * fn + self.smooth
        )
        class_weights = self.tversky_class_weights.to(
            device=logits.device, dtype=torch.float32
        )
        class_weights = class_weights / class_weights.sum()
        tversky_loss = 1.0 - (tversky * class_weights).sum()
        return ce + tversky_loss

    def forward(self, outputs, targets):
        if isinstance(outputs, (tuple, list)):
            main, aux_half, aux_quarter = outputs
        else:
            main, aux_half, aux_quarter = outputs, None, None

        total = self._single_loss(main, targets)

        if aux_half is not None:
            aux_half = F.interpolate(
                aux_half.float(), size=targets.shape[1:],
                mode="trilinear", align_corners=False
            )
            total = total + self.aux_half_weight * self._single_loss(
                aux_half, targets
            )

        if aux_quarter is not None:
            aux_quarter = F.interpolate(
                aux_quarter.float(), size=targets.shape[1:],
                mode="trilinear", align_corners=False
            )
            total = total + self.aux_quarter_weight * self._single_loss(
                aux_quarter, targets
            )
        return total

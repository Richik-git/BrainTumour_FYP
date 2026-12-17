import math

import torch

from src.losses_v3 import DeepSupervisionTverskyCE


class DeepSupervisionRegionTverskyCE(
    DeepSupervisionTverskyCE
):
    """
    Original V3 loss with additional hierarchical
    region-level Dice supervision.

    WT: labels 1, 2, 3
    TC: labels 2, 3
    ET: label 3

    Region supervision is applied only to the
    main segmentation output.
    """

    def __init__(
        self,
        region_loss_weight=0.5,
        region_weights=(1.0, 1.0, 1.0),
        **kwargs
    ):
        super().__init__(**kwargs)

        if (
            not math.isfinite(region_loss_weight)
            or region_loss_weight < 0
        ):
            raise ValueError("Invalid region loss weight.")

        weights = torch.tensor(
            region_weights,
            dtype=torch.float32
        )

        if (
            weights.shape != (3,)
            or not torch.isfinite(weights).all()
            or (weights < 0).any()
            or weights.sum() <= 0
        ):
            raise ValueError("Invalid region weights.")

        self.region_loss_weight = region_loss_weight

        self.register_buffer(
            "region_weights",
            weights / weights.sum()
        )

    def _region_loss(self, logits, targets):

        # Perform loss calculations in FP32.
        logits = logits.float()

        probs = torch.softmax(logits, dim=1)

        # Construct hierarchical region probabilities.
        wt_prob = probs[:, 1:].sum(dim=1)
        tc_prob = probs[:, 2:].sum(dim=1)
        et_prob = probs[:, 3]

        region_probs = torch.stack(
            [wt_prob, tc_prob, et_prob],
            dim=1
        )

        # Construct ground-truth region masks.
        wt_target = (targets > 0).float()

        tc_target = (
            (targets == 2) | (targets == 3)
        ).float()

        et_target = (targets == 3).float()

        region_targets = torch.stack(
            [wt_target, tc_target, et_target],
            dim=1
        )

        # Aggregate over batch and spatial dimensions.
        dims = (0, 2, 3, 4)

        intersection = (
            region_probs * region_targets
        ).sum(dims)

        denominator = (
            region_probs.sum(dims)
            + region_targets.sum(dims)
        )

        dice = (
            2.0 * intersection + self.smooth
        ) / (
            denominator + self.smooth
        )

        region_dice_loss = 1.0 - dice

        return (
            region_dice_loss * self.region_weights
        ).sum()

    def forward(self, outputs, targets):

        # Preserve the original V3 loss.
        baseline_loss = super().forward(
            outputs,
            targets
        )

        # Allow exact baseline recovery.
        if self.region_loss_weight == 0:
            return baseline_loss

        # Extract the main segmentation output.
        if isinstance(outputs, (tuple, list)):
            main = outputs[0]
        else:
            main = outputs

        region_loss = self._region_loss(
            main,
            targets
        )

        total_loss = (
            baseline_loss
            + self.region_loss_weight * region_loss
        )

        return total_loss
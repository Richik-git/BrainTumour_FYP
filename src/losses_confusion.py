
import math

import torch

from src.losses_v3 import DeepSupervisionTverskyCE


class DeepSupervisionConfusionTverskyCE(
    DeepSupervisionTverskyCE
):
    """
    Baseline deep-supervision CE + Tversky loss
    with an additional class-balanced pairwise
    misclassification penalty.

    Class order:
        0: Background
        1: Edema
        2: Non-enhancing tumor
        3: Enhancing tumor
    """

    def __init__(
        self,
        confusion_loss_weight=0.5,
        confusion_cost_matrix=None,
        **kwargs
    ):

        super().__init__(**kwargs)

        if (
            not math.isfinite(confusion_loss_weight)
            or confusion_loss_weight < 0
        ):
            raise ValueError(
                "Invalid confusion loss weight"
            )

        if confusion_cost_matrix is None:

            confusion_cost_matrix = [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 1.0, 0.0]
            ]

        cost_matrix = torch.tensor(
            confusion_cost_matrix,
            dtype=torch.float32
        )

        if cost_matrix.shape != (4, 4):
            raise ValueError(
                "Cost matrix must have shape (4, 4)"
            )

        if not torch.isfinite(cost_matrix).all():
            raise ValueError(
                "Cost matrix must contain finite values"
            )

        if (cost_matrix < 0).any():
            raise ValueError(
                "Costs must be non-negative"
            )

        if (cost_matrix.diagonal() != 0).any():
            raise ValueError(
                "Diagonal costs must be zero"
            )

        if (cost_matrix[0] != 0).any():
            raise ValueError(
                "Background row must be zero"
            )

        self.confusion_loss_weight = float(
            confusion_loss_weight
        )

        self.register_buffer(
            "confusion_cost_matrix",
            cost_matrix
        )

    def _confusion_loss(self, logits, targets):

        # FP32 probability calculation for numerical
        # stability during mixed-precision training.
        probs = torch.softmax(
            logits.float(),
            dim=1
        )

        class_losses = []
        class_presence = []

        for class_id in (1, 2, 3):

            mask = (
                targets == class_id
            ).float()

            voxel_count = mask.sum()

            costs = self.confusion_cost_matrix[
                class_id
            ].view(1, 4, 1, 1, 1)

            expected_cost = (
                probs * costs
            ).sum(dim=1)

            class_loss = (
                (expected_cost * mask).sum()
                / voxel_count.clamp_min(1.0)
            )

            class_losses.append(class_loss)

            class_presence.append(
                (voxel_count > 0).float()
            )

        class_losses = torch.stack(
            class_losses
        )

        class_presence = torch.stack(
            class_presence
        )

        confusion_loss = (
            (class_losses * class_presence).sum()
            / class_presence.sum().clamp_min(1.0)
        )

        return confusion_loss

    def forward(self, outputs, targets):

        baseline_loss = super().forward(
            outputs,
            targets
        )

        # Exact baseline-equivalence path.
        if self.confusion_loss_weight == 0:

            return baseline_loss

        main_logits = (
            outputs[0]
            if isinstance(outputs, (tuple, list))
            else outputs
        )

        additional_loss = self._confusion_loss(
            main_logits,
            targets
        )

        return (
            baseline_loss
            + self.confusion_loss_weight
            * additional_loss
        )

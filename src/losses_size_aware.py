import math
import torch

from src.losses_v3 import DeepSupervisionTverskyCE


class DeepSupervisionSizeAwareTverskyCE(
    DeepSupervisionTverskyCE
):

    def __init__(
        self,
        size_loss_weight=0.5,
        reference_net_voxels=8283.0,
        max_size_weight=3.0,
        **kwargs
    ):

        super().__init__(**kwargs)

        if (
            not math.isfinite(size_loss_weight)
            or size_loss_weight < 0
        ):
            raise ValueError(
                "Invalid size loss weight"
            )

        if (
            not math.isfinite(reference_net_voxels)
            or reference_net_voxels <= 0
        ):
            raise ValueError(
                "Invalid reference NET size"
            )

        if (
            not math.isfinite(max_size_weight)
            or max_size_weight <= 0
        ):
            raise ValueError(
                "Invalid maximum size weight"
            )

        self.size_loss_weight = float(
            size_loss_weight
        )

        self.reference_net_voxels = float(
            reference_net_voxels
        )

        self.max_size_weight = float(
            max_size_weight
        )

        self.size_alpha = float(
            kwargs.get("alpha", 0.4)
        )

        self.size_beta = float(
            kwargs.get("beta", 0.6)
        )

        self.size_smooth = float(
            kwargs.get("smooth", 1e-5)
        )


    def _size_weights(self, net_counts):

        net_counts = net_counts.float()

        weights = torch.sqrt(
            self.reference_net_voxels
            / net_counts.clamp_min(1.0)
        )

        weights = weights.clamp(
            max=self.max_size_weight
        )

        return torch.where(
            net_counts > 0,
            weights,
            torch.zeros_like(weights)
        )


    def _size_aware_loss(self, logits, targets):

        # Compute in FP32 for numerical stability.
        probs = torch.softmax(
            logits.float(),
            dim=1
        )

        net_probs = probs[:, 2]

        net_targets = (
            targets == 2
        ).float()

        spatial_dims = (1, 2, 3)

        net_counts = net_targets.sum(
            dim=spatial_dims
        )

        tp = (
            net_probs * net_targets
        ).sum(dim=spatial_dims)

        fp = (
            net_probs * (1.0 - net_targets)
        ).sum(dim=spatial_dims)

        fn = (
            (1.0 - net_probs) * net_targets
        ).sum(dim=spatial_dims)

        tversky = (
            tp + self.size_smooth
        ) / (
            tp
            + self.size_alpha * fp
            + self.size_beta * fn
            + self.size_smooth
        )

        net_loss = 1.0 - tversky

        weights = self._size_weights(
            net_counts
        )

        weighted_loss = weights * net_loss

        return weighted_loss.mean()


    def forward(self, outputs, targets):

        baseline_loss = super().forward(
            outputs,
            targets
        )

        if self.size_loss_weight == 0:
            return baseline_loss

        main_logits = (
            outputs[0]
            if isinstance(outputs, (tuple, list))
            else outputs
        )

        additional_loss = self._size_aware_loss(
            main_logits,
            targets
        )

        return (
            baseline_loss
            + self.size_loss_weight
            * additional_loss
        )
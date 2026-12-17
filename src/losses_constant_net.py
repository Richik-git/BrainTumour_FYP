import torch

from src.losses_size_aware import (
    DeepSupervisionSizeAwareTverskyCE
)


class DeepSupervisionConstantNETTverskyCE(
    DeepSupervisionSizeAwareTverskyCE
):

    """
    Constant-weight NET-specific loss ablation.

    Preserves the baseline loss and additional
    NET-specific Tversky term from Experiment C.

    Removes size-dependent weighting.
    """

    def _size_weights(self, net_counts):

        return (net_counts > 0).float()
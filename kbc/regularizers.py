# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from abc import ABC, abstractmethod
from typing import Tuple

import torch
from torch import nn


class Regularizer(nn.Module, ABC):
    """Abstract base class for knowledge base embedding regularizers.

    Subclasses implement ``forward`` to compute a scalar regularization loss
    from a tuple of embedding tensors returned by a model's ``forward`` pass.
    """

    @abstractmethod
    def forward(self, factors: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Compute the regularization term for the given embedding factors.

        Args:
            factors: A tuple of embedding tensors, typically
                     ``(lhs_emb, rel_emb, rhs_emb)`` or their moduli.

        Returns:
            A scalar tensor representing the regularization loss.
        """
        pass


class F2(Regularizer):
    """Squared Frobenius (L2) regularizer.

    Penalizes the sum of squared embedding values across all factors,
    normalized by batch size.

    Args:
        weight: Regularization strength (lambda). Higher values impose
                stronger regularization.
    """

    def __init__(self, weight: float) -> None:
        super(F2, self).__init__()
        self.weight = weight

    def forward(self, factors: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Compute mean squared L2 penalty across all embedding factors.

        Args:
            factors: Tuple of embedding tensors of shape ``(batch_size, dim)``.

        Returns:
            Scalar regularization loss.
        """
        norm = 0
        for f in factors:
            norm += self.weight * torch.sum(f ** 2)
        return norm / factors[0].shape[0]


class N3(Regularizer):
    """Nuclear 3-norm (N3) regularizer.

    Penalizes the sum of cubed absolute embedding values across all factors,
    normalized by batch size.  This regularizer, introduced in the ICML 2018
    paper, encourages sparse, low-magnitude embeddings while remaining
    compatible with complex (ComplEx) models.

    Args:
        weight: Regularization strength (lambda).
    """

    def __init__(self, weight: float) -> None:
        super(N3, self).__init__()
        self.weight = weight

    def forward(self, factors: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Compute mean N3 penalty across all embedding factors.

        Args:
            factors: Tuple of embedding tensors of shape ``(batch_size, dim)``.

        Returns:
            Scalar regularization loss.
        """
        norm = 0
        for f in factors:
            norm += self.weight * torch.sum(
                torch.abs(f) ** 3
            )
        return norm / factors[0].shape[0]

# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import tqdm
import torch
from torch import nn
from torch import optim

from kbc.models import KBCModel
from kbc.regularizers import Regularizer


class KBCOptimizer(object):
    """Training optimizer wrapper for knowledge base completion models.

    Wraps a KBC model, a regularizer, and a PyTorch optimizer to provide a
    single ``epoch`` call that iterates over shuffled mini-batches, computes
    the combined cross-entropy + regularization loss, and performs a gradient
    update.

    Args:
        model: The KBC model to train (must expose a ``forward`` method that
               returns ``(scores, factors)``).
        regularizer: Regularizer applied to the embedding factors returned by
                     ``model.forward``.
        optimizer: A PyTorch optimizer (e.g. ``torch.optim.Adagrad``) already
                   constructed for ``model.parameters()``.
        batch_size: Number of training triples per gradient update step.
        verbose: If ``True``, display a tqdm progress bar during training.
    """

    def __init__(
            self, model: KBCModel, regularizer: Regularizer, optimizer: optim.Optimizer, batch_size: int = 256,
            verbose: bool = True
    ) -> None:
        self.model = model
        self.regularizer = regularizer
        self.optimizer = optimizer
        self.batch_size = batch_size
        self.verbose = verbose

    def epoch(self, examples: torch.LongTensor) -> float:
        """Run one full training epoch over the provided triples.

        Shuffles ``examples``, then iterates in mini-batches.  For each batch
        the method computes cross-entropy loss on right-hand-side prediction
        plus the regularization term, back-propagates, and updates parameters.

        Args:
            examples: LongTensor of shape ``(n_triples, 3)`` containing
                      (lhs, rel, rhs) training triples.

        Returns:
            The total (fit + regularization) loss for the final mini-batch of
            the epoch (for logging purposes).
        """
        actual_examples = examples[torch.randperm(examples.shape[0]), :]
        loss = nn.CrossEntropyLoss(reduction='mean')
        with tqdm.tqdm(total=examples.shape[0], unit='ex', disable=not self.verbose) as bar:
            bar.set_description(f'train loss')
            b_begin = 0
            while b_begin < examples.shape[0]:
                input_batch = actual_examples[
                    b_begin:b_begin + self.batch_size
                ].cuda()

                predictions, factors = self.model.forward(input_batch)
                truth = input_batch[:, 2]

                l_fit = loss(predictions, truth)
                l_reg = self.regularizer.forward(factors)
                l = l_fit + l_reg

                self.optimizer.zero_grad()
                l.backward()
                self.optimizer.step()
                b_begin += self.batch_size
                bar.update(input_batch.shape[0])
                bar.set_postfix(loss=f'{l.item():.0f}')
        return l.item()

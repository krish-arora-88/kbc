# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from pathlib import Path
import pkg_resources
import pickle
from typing import Dict, Tuple, List

import numpy as np
import torch
from kbc.models import KBCModel


DATA_PATH = Path(pkg_resources.resource_filename('kbc', 'data/'))


class Dataset(object):
    """Knowledge base dataset loader and evaluator.

    Loads pre-processed train / valid / test splits from pickle files produced
    by ``process_datasets.py`` and provides utilities for feeding data to a
    model and computing filtered ranking metrics.

    Args:
        name: Name of the dataset subfolder inside ``kbc/data/``
              (e.g. ``"FB15K"`` or ``"WN18RR"``).

    Attributes:
        root: Path to the dataset directory.
        data: Dictionary mapping split name to a NumPy array of
              ``(lhs, rel, rhs)`` triples.
        n_entities: Total number of unique entities.
        n_predicates: Total number of unique predicates (doubled to include
                      reciprocal relations).
        to_skip: Filtered-metric lookup table.  ``to_skip[side][(s, r)]``
                 gives the list of objects that are considered correct and
                 should be masked during ranking.
    """

    def __init__(self, name: str) -> None:
        self.root = DATA_PATH / name

        self.data = {}
        for f in ['train', 'test', 'valid']:
            in_file = open(str(self.root / (f + '.pickle')), 'rb')
            self.data[f] = pickle.load(in_file)

        maxis = np.max(self.data['train'], axis=0)
        self.n_entities = int(max(maxis[0], maxis[2]) + 1)
        self.n_predicates = int(maxis[1] + 1)
        self.n_predicates *= 2

        inp_f = open(str(self.root / f'to_skip.pickle'), 'rb')
        self.to_skip: Dict[str, Dict[Tuple[int, int], List[int]]] = pickle.load(inp_f)
        inp_f.close()

    def get_examples(self, split: str) -> np.ndarray:
        """Return the raw NumPy array for a given data split.

        Args:
            split: One of ``"train"``, ``"valid"``, or ``"test"``.

        Returns:
            NumPy array of shape ``(n_triples, 3)`` with uint64 values.
        """
        return self.data[split]

    def get_train(self) -> np.ndarray:
        """Return the augmented training set including reciprocal triples.

        Each training triple ``(lhs, rel, rhs)`` is accompanied by its
        reciprocal ``(rhs, rel + n_predicates//2, lhs)``, doubling the
        training set size.

        Returns:
            NumPy array of shape ``(2 * n_train_triples, 3)``.
        """
        copy = np.copy(self.data['train'])
        tmp = np.copy(copy[:, 0])
        copy[:, 0] = copy[:, 2]
        copy[:, 2] = tmp
        copy[:, 1] += self.n_predicates // 2  # has been multiplied by two.
        return np.vstack((self.data['train'], copy))

    def eval(
            self, model: KBCModel, split: str, n_queries: int = -1, missing_eval: str = 'both',
            at: Tuple[int, ...] = (1, 3, 10)
    ) -> Tuple[Dict[str, float], Dict[str, torch.FloatTensor]]:
        """Evaluate a model on a given data split using filtered ranking metrics.

        Args:
            model: The KBC model to evaluate.
            split: Data split to evaluate on (``"train"``, ``"valid"``,
                   or ``"test"``).
            n_queries: Number of queries to sample. Evaluates all queries
                       when set to ``-1``.
            missing_eval: Which side to evaluate: ``"lhs"``, ``"rhs"``,
                          or ``"both"``.
            at: Hits@k thresholds to compute.

        Returns:
            A tuple ``(mean_reciprocal_rank, hits_at)`` where both are
            dictionaries keyed by ``"lhs"`` / ``"rhs"`` (or both).
            ``mean_reciprocal_rank[side]`` is a float; ``hits_at[side]``
            is a FloatTensor of length ``len(at)``.
        """
        test = self.get_examples(split)
        examples = torch.from_numpy(test.astype('int64')).cuda()
        missing = [missing_eval]
        if missing_eval == 'both':
            missing = ['rhs', 'lhs']

        mean_reciprocal_rank: Dict[str, float] = {}
        hits_at: Dict[str, torch.FloatTensor] = {}

        for m in missing:
            q = examples.clone()
            if n_queries > 0:
                permutation = torch.randperm(len(examples))[:n_queries]
                q = examples[permutation]
            if m == 'lhs':
                tmp = torch.clone(q[:, 0])
                q[:, 0] = q[:, 2]
                q[:, 2] = tmp
                q[:, 1] += self.n_predicates // 2
            ranks = model.get_ranking(q, self.to_skip[m], batch_size=500)
            mean_reciprocal_rank[m] = torch.mean(1. / ranks).item()
            hits_at[m] = torch.FloatTensor((list(map(
                lambda x: torch.mean((ranks <= x).float()).item(),
                at
            ))))

        return mean_reciprocal_rank, hits_at

    def get_shape(self) -> Tuple[int, int, int]:
        """Return the shape of the entity-relation-entity space.

        Returns:
            Tuple ``(n_entities, n_predicates, n_entities)``.
        """
        return self.n_entities, self.n_predicates, self.n_entities

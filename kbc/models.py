# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from abc import ABC, abstractmethod
from typing import Tuple, List, Dict, Optional
import torch
from torch import nn


class KBCModel(nn.Module, ABC):
    """Abstract base class for Knowledge Base Completion models.

    Subclasses must implement ``get_rhs``, ``get_queries``, and ``score``
    so that they can be used with the shared ``get_ranking`` evaluation loop.
    """

    @abstractmethod
    def get_rhs(self, chunk_begin: int, chunk_size: int) -> torch.Tensor:
        """Return right-hand-side entity embeddings for a chunk of entities.

        Args:
            chunk_begin: Index of the first entity in this chunk.
            chunk_size: Number of entities to include in the chunk.

        Returns:
            A tensor of shape ``(embedding_dim, chunk_size)`` ready for
            dot-product scoring against query representations.
        """
        pass

    @abstractmethod
    def get_queries(self, queries: torch.Tensor) -> torch.Tensor:
        """Return query representations for a batch of (lhs, rel, rhs) triples.

        Args:
            queries: LongTensor of shape ``(batch_size, 3)`` containing
                     (lhs, rel, rhs) indices.

        Returns:
            A float tensor of shape ``(batch_size, embedding_dim)``
            representing each query in the scoring space.
        """
        pass

    @abstractmethod
    def score(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the scalar score for each (lhs, rel, rhs) triple.

        Args:
            x: LongTensor of shape ``(batch_size, 3)`` containing
               (lhs, rel, rhs) indices.

        Returns:
            A float tensor of shape ``(batch_size, 1)`` with one score per triple.
        """
        pass

    def get_ranking(
            self, queries: torch.Tensor,
            filters: Dict[Tuple[int, int], List[int]],
            batch_size: int = 1000, chunk_size: int = -1
    ) -> torch.Tensor:
        """Return filtered ranking for each query triple.

        For each query ``(lhs, rel, rhs)`` the method computes, over all
        candidate entities, how many score at least as high as the true answer
        after masking out known true answers (filtered setting).

        Args:
            queries: LongTensor of shape ``(n_queries, 3)`` with
                     (lhs, rel, rhs) indices.
            filters: Mapping from ``(lhs, rel)`` to a list of rhs entities that
                     should be filtered out of the ranking (all known correct
                     answers in the dataset).
            batch_size: Maximum number of queries processed simultaneously.
            chunk_size: Maximum number of candidate entities scored at once.
                        Defaults to all entities when set to ``-1``.

        Returns:
            A float tensor of shape ``(n_queries,)`` where each entry is the
            filtered rank of the correct answer (1 = best).
        """
        if chunk_size < 0:
            chunk_size = self.sizes[2]
        ranks = torch.ones(len(queries))
        with torch.no_grad():
            c_begin = 0
            while c_begin < self.sizes[2]:
                b_begin = 0
                rhs = self.get_rhs(c_begin, chunk_size)
                while b_begin < len(queries):
                    these_queries = queries[b_begin:b_begin + batch_size]
                    q = self.get_queries(these_queries)

                    scores = q @ rhs
                    targets = self.score(these_queries)

                    # set filtered and true scores to -1e6 to be ignored
                    # take care that scores are chunked
                    for i, query in enumerate(these_queries):
                        filter_out = filters[(query[0].item(), query[1].item())]
                        filter_out += [queries[b_begin + i, 2].item()]
                        if chunk_size < self.sizes[2]:
                            filter_in_chunk = [
                                int(x - c_begin) for x in filter_out
                                if c_begin <= x < c_begin + chunk_size
                            ]
                            scores[i, torch.LongTensor(filter_in_chunk)] = -1e6
                        else:
                            scores[i, torch.LongTensor(filter_out)] = -1e6
                    ranks[b_begin:b_begin + batch_size] += torch.sum(
                        (scores >= targets).float(), dim=1
                    ).cpu()

                    b_begin += batch_size

                c_begin += chunk_size
        return ranks


class CP(KBCModel):
    """Canonical Polyadic (CP) decomposition model for knowledge base completion.

    Represents each entity and relation as a separate real-valued embedding
    and scores a triple ``(lhs, rel, rhs)`` with the three-way dot product
    ``lhs · rel · rhs``.

    Args:
        sizes: Triple ``(n_lhs_entities, n_relations, n_rhs_entities)``.
               For most KBC datasets lhs and rhs share the same entity vocab,
               so ``sizes[0] == sizes[2]``.
        rank: Dimensionality of the entity and relation embeddings.
        init_size: Scale factor applied to the initial random weights.
    """

    def __init__(
            self, sizes: Tuple[int, int, int], rank: int,
            init_size: float = 1e-3
    ) -> None:
        super(CP, self).__init__()
        self.sizes = sizes
        self.rank = rank

        self.lhs = nn.Embedding(sizes[0], rank, sparse=True)
        self.rel = nn.Embedding(sizes[1], rank, sparse=True)
        self.rhs = nn.Embedding(sizes[2], rank, sparse=True)

        self.lhs.weight.data *= init_size
        self.rel.weight.data *= init_size
        self.rhs.weight.data *= init_size

    def score(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the CP score for each triple.

        Args:
            x: LongTensor of shape ``(batch_size, 3)`` with (lhs, rel, rhs) ids.

        Returns:
            Float tensor of shape ``(batch_size, 1)``.
        """
        lhs = self.lhs(x[:, 0])
        rel = self.rel(x[:, 1])
        rhs = self.rhs(x[:, 2])

        return torch.sum(lhs * rel * rhs, 1, keepdim=True)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """Forward pass returning scores over all entities and embedding factors.

        Args:
            x: LongTensor of shape ``(batch_size, 3)`` with (lhs, rel, rhs) ids.

        Returns:
            A tuple ``(scores, factors)`` where:
            - ``scores`` is a float tensor of shape ``(batch_size, n_entities)``
              giving the score of each candidate rhs entity for each query.
            - ``factors`` is a tuple ``(lhs_emb, rel_emb, rhs_emb)`` used by
              the regularizer.
        """
        lhs = self.lhs(x[:, 0])
        rel = self.rel(x[:, 1])
        rhs = self.rhs(x[:, 2])
        return (lhs * rel) @ self.rhs.weight.t(), (lhs, rel, rhs)

    def get_rhs(self, chunk_begin: int, chunk_size: int) -> torch.Tensor:
        """Return transposed rhs embeddings for a chunk of entities.

        Args:
            chunk_begin: Index of the first entity in the chunk.
            chunk_size: Number of entities in the chunk.

        Returns:
            Float tensor of shape ``(rank, chunk_size)``.
        """
        return self.rhs.weight.data[
            chunk_begin:chunk_begin + chunk_size
        ].transpose(0, 1)

    def get_queries(self, queries: torch.Tensor) -> torch.Tensor:
        """Return lhs * rel query vectors for a batch of triples.

        Args:
            queries: LongTensor of shape ``(batch_size, 3)``.

        Returns:
            Float tensor of shape ``(batch_size, rank)``.
        """
        return self.lhs(queries[:, 0]).data * self.rel(queries[:, 1]).data


class ComplEx(KBCModel):
    """ComplEx decomposition model for knowledge base completion.

    Uses complex-valued embeddings where each entity/relation embedding of
    dimension ``rank`` is stored as a ``2*rank`` real vector (first half = real
    part, second half = imaginary part).  Scoring follows the Hermitian inner
    product of the form ``Re(<lhs, rel, conj(rhs)>)``.

    Reference: Trouillon et al., "Complex Embeddings for Simple Link
    Prediction", ICML 2016.

    Args:
        sizes: Triple ``(n_lhs_entities, n_relations, n_rhs_entities)``.
               Entities share a single embedding table (``sizes[0] == sizes[2]``
               is assumed).
        rank: Half the total embedding width (real and imaginary parts each
              have ``rank`` dimensions).
        init_size: Scale factor applied to the initial random weights.
    """

    def __init__(
            self, sizes: Tuple[int, int, int], rank: int,
            init_size: float = 1e-3
    ) -> None:
        super(ComplEx, self).__init__()
        self.sizes = sizes
        self.rank = rank

        self.embeddings = nn.ModuleList([
            nn.Embedding(s, 2 * rank, sparse=True)
            for s in sizes[:2]
        ])
        self.embeddings[0].weight.data *= init_size
        self.embeddings[1].weight.data *= init_size

    def score(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the ComplEx score for each triple.

        Args:
            x: LongTensor of shape ``(batch_size, 3)`` with (lhs, rel, rhs) ids.

        Returns:
            Float tensor of shape ``(batch_size, 1)``.
        """
        lhs = self.embeddings[0](x[:, 0])
        rel = self.embeddings[1](x[:, 1])
        rhs = self.embeddings[0](x[:, 2])

        lhs = lhs[:, :self.rank], lhs[:, self.rank:]
        rel = rel[:, :self.rank], rel[:, self.rank:]
        rhs = rhs[:, :self.rank], rhs[:, self.rank:]

        return torch.sum(
            (lhs[0] * rel[0] - lhs[1] * rel[1]) * rhs[0] +
            (lhs[0] * rel[1] + lhs[1] * rel[0]) * rhs[1],
            1, keepdim=True
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """Forward pass returning scores over all entities and embedding moduli.

        Args:
            x: LongTensor of shape ``(batch_size, 3)`` with (lhs, rel, rhs) ids.

        Returns:
            A tuple ``(scores, factors)`` where:
            - ``scores`` is a float tensor of shape ``(batch_size, n_entities)``.
            - ``factors`` is a tuple ``(|lhs|, |rel|, |rhs|)`` (element-wise
              modulus) used by the N3 regularizer.
        """
        lhs = self.embeddings[0](x[:, 0])
        rel = self.embeddings[1](x[:, 1])
        rhs = self.embeddings[0](x[:, 2])

        lhs = lhs[:, :self.rank], lhs[:, self.rank:]
        rel = rel[:, :self.rank], rel[:, self.rank:]
        rhs = rhs[:, :self.rank], rhs[:, self.rank:]

        to_score = self.embeddings[0].weight
        to_score = to_score[:, :self.rank], to_score[:, self.rank:]
        return (
            (lhs[0] * rel[0] - lhs[1] * rel[1]) @ to_score[0].transpose(0, 1) +
            (lhs[0] * rel[1] + lhs[1] * rel[0]) @ to_score[1].transpose(0, 1)
        ), (
            torch.sqrt(lhs[0] ** 2 + lhs[1] ** 2),
            torch.sqrt(rel[0] ** 2 + rel[1] ** 2),
            torch.sqrt(rhs[0] ** 2 + rhs[1] ** 2)
        )

    def get_rhs(self, chunk_begin: int, chunk_size: int) -> torch.Tensor:
        """Return transposed entity embeddings for a chunk.

        Args:
            chunk_begin: Index of the first entity in the chunk.
            chunk_size: Number of entities in the chunk.

        Returns:
            Float tensor of shape ``(2 * rank, chunk_size)``.
        """
        return self.embeddings[0].weight.data[
            chunk_begin:chunk_begin + chunk_size
        ].transpose(0, 1)

    def get_queries(self, queries: torch.Tensor) -> torch.Tensor:
        """Return complex query vectors for a batch of triples.

        Computes ``lhs * conj(rel)`` in the complex sense and concatenates
        real and imaginary parts into a single ``2*rank`` vector per query.

        Args:
            queries: LongTensor of shape ``(batch_size, 3)``.

        Returns:
            Float tensor of shape ``(batch_size, 2 * rank)``.
        """
        lhs = self.embeddings[0](queries[:, 0])
        rel = self.embeddings[1](queries[:, 1])
        lhs = lhs[:, :self.rank], lhs[:, self.rank:]
        rel = rel[:, :self.rank], rel[:, self.rank:]

        return torch.cat([
            lhs[0] * rel[0] - lhs[1] * rel[1],
            lhs[0] * rel[1] + lhs[1] * rel[0]
        ], 1)

"""Cross-encoder reranking module for refining retrieval results.

Uses the ``cross-encoder/ms-marco-MiniLM-L-6-v2`` model from
sentence-transformers to score query–passage pairs and reorder candidates.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

from llama_index.core.schema import NodeWithScore

from src.core.config import get_settings

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

_DEFAULT_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    """Reranks retrieved nodes using a cross-encoder model.

    The model is loaded lazily on the first call to :meth:`rerank` and
    reused for subsequent calls.

    Args:
        model_name: HuggingFace model identifier for the cross-encoder.
    """

    def __init__(self, model_name: str = _DEFAULT_CROSS_ENCODER) -> None:
        self.model_name = model_name
        self._cross_encoder: object | None = None  # lazy
        self.settings = get_settings()

    # ------------------------------------------------------------------
    # Lazy model loading
    # ------------------------------------------------------------------

    def _ensure_model(self) -> CrossEncoder:  # type: ignore[name-defined]
        """Load the cross-encoder model if not already loaded.

        Returns:
            A ``sentence_transformers.CrossEncoder`` instance.
        """
        if self._cross_encoder is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading cross-encoder model: %s", self.model_name)
            start = time.perf_counter()
            self._cross_encoder = CrossEncoder(self.model_name)
            elapsed = time.perf_counter() - start
            logger.info(
                "Cross-encoder loaded in %.2fs",
                elapsed,
            )
        return self._cross_encoder  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Reranking
    # ------------------------------------------------------------------

    def rerank(
        self,
        query: str,
        nodes: list[NodeWithScore],
        top_n: int | None = None,
    ) -> list[NodeWithScore]:
        """Rerank nodes by cross-encoder relevance to the query.

        Args:
            query: The user query.
            nodes: Candidate nodes from the retrieval stage.
            top_n: Number of top results to return. Defaults to
                ``RERANK_TOP_N`` from settings.

        Returns:
            Re-scored and sorted :class:`NodeWithScore` list (descending).
        """
        top_n = top_n or self.settings.RERANK_TOP_N

        if not nodes:
            logger.warning("rerank called with empty node list")
            return []

        cross_encoder = self._ensure_model()

        # Build query–passage pairs
        pairs: list[list[str]] = [[query, node.node.get_content()] for node in nodes]

        start = time.perf_counter()
        scores = cross_encoder.predict(pairs)
        elapsed_ms = (time.perf_counter() - start) * 1000

        # Attach cross-encoder scores
        reranked: list[NodeWithScore] = []
        for node, ce_score in zip(nodes, scores, strict=False):
            reranked.append(
                NodeWithScore(
                    node=node.node,
                    score=float(ce_score),
                )
            )

        # Sort descending by cross-encoder score
        reranked.sort(key=lambda n: n.score or 0.0, reverse=True)

        # Log individual scores for observability
        for rank, nws in enumerate(reranked[:top_n], start=1):
            source = nws.node.metadata.get("source", "?")
            logger.debug(
                "Rerank #%d — score=%.4f, source=%s",
                rank,
                nws.score or 0.0,
                source,
            )

        logger.info(
            "Reranked %d → %d nodes in %.1fms",
            len(nodes),
            min(top_n, len(reranked)),
            elapsed_ms,
        )
        return reranked[:top_n]

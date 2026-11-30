"""Main RAG query engine orchestrator.

Coordinates the full retrieval-augmented generation pipeline:
embed → retrieve → rerank → prompt → LLM → answer with citations.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field

from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.llms.groq import Groq

from src.core.config import get_settings
from src.core.reranker import Reranker
from src.core.retriever import HybridRetriever

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Data classes
# ------------------------------------------------------------------


@dataclass
class SourceCitation:
    """A single source reference attached to an answer."""

    text: str
    source: str
    page: int | None = None
    score: float = 0.0


@dataclass
class QueryResult:
    """Container for a RAG query response."""

    answer: str
    sources: list[SourceCitation] = field(default_factory=list)
    latency_ms: float = 0.0
    tokens_used: int = 0


# ------------------------------------------------------------------
# System prompt
# ------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a helpful document assistant. Answer the user's question using ONLY \
the provided context excerpts below. Follow these rules strictly:

1. Base your answer exclusively on the context provided.
2. Cite the source document and page number for every claim (e.g. [Source: filename.pdf, Page 3]).
3. If the context does not contain enough information to answer, respond with:
   "I don't have enough information in the provided documents to answer this question."
4. Do not make up facts or use external knowledge.
5. Be concise, accurate, and well-structured.
"""


class RAGQueryEngine:
    """End-to-end RAG query engine.

    Orchestrates retrieval, reranking, prompt construction, and LLM
    inference via Groq.

    Args:
        retriever: Pre-configured :class:`HybridRetriever`.
        reranker: Pre-configured :class:`Reranker`.
    """

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.settings = get_settings()
        self.retriever = retriever or HybridRetriever()
        self.reranker = reranker or Reranker()

        self.llm = Groq(
            model=self.settings.GROQ_MODEL,
            api_key=self.settings.GROQ_API_KEY,
        )
        logger.info("RAGQueryEngine initialised (model=%s)", self.settings.GROQ_MODEL)

    # ------------------------------------------------------------------
    # Synchronous query
    # ------------------------------------------------------------------

    def query(
        self,
        question: str,
        tenant_id: str | None = None,
        chat_history: list[dict[str, str]] | None = None,
    ) -> QueryResult:
        """Execute the full RAG pipeline synchronously.

        Pipeline:
            1. Retrieve candidates (hybrid search).
            2. Rerank candidates with cross-encoder.
            3. Build prompt with context + question + history.
            4. Call Groq LLM.
            5. Package answer with source citations.

        Args:
            question: The user's natural-language question.
            tenant_id: Tenant scope for retrieval.
            chat_history: Optional list of ``{"role": ..., "content": ...}``
                dicts representing prior turns.

        Returns:
            A :class:`QueryResult` with the answer, sources, and metrics.
        """
        start = time.perf_counter()

        # 1. Retrieve
        retrieved_nodes = self.retriever.retrieve(
            query=question,
            top_k=self.settings.SIMILARITY_TOP_K,
            tenant_id=tenant_id,
        )

        # 2. Rerank
        reranked_nodes = self.reranker.rerank(
            query=question,
            nodes=retrieved_nodes,
            top_n=self.settings.RERANK_TOP_N,
        )

        # 3. Build prompt
        messages = self._build_messages(question, reranked_nodes, chat_history)

        # 4. Call LLM
        try:
            response = self.llm.chat(messages)
            answer_text = response.message.content or ""
            tokens_used = 0
            if hasattr(response, "raw") and response.raw:
                usage = getattr(response.raw, "usage", None)
                if usage:
                    tokens_used = getattr(usage, "total_tokens", 0)
        except Exception as exc:
            logger.error("LLM call failed: %s", exc, exc_info=True)
            answer_text = (
                "I encountered an error while generating the answer. Please try again later."
            )
            tokens_used = 0

        # 5. Build result
        sources = self._extract_sources(reranked_nodes)
        latency_ms = (time.perf_counter() - start) * 1000

        logger.info(
            "Query completed in %.1fms (tokens=%d, sources=%d)",
            latency_ms,
            tokens_used,
            len(sources),
        )

        return QueryResult(
            answer=answer_text,
            sources=sources,
            latency_ms=latency_ms,
            tokens_used=tokens_used,
        )

    # ------------------------------------------------------------------
    # Async streaming query
    # ------------------------------------------------------------------

    async def astream_query(
        self,
        question: str,
        tenant_id: str | None = None,
        chat_history: list[dict[str, str]] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Stream the RAG answer token-by-token.

        Retrieval and reranking are performed up-front; only the LLM
        generation is streamed.

        Yields:
            Individual tokens / chunks from the LLM.
        """
        # Retrieve and rerank (CPU-bound – run in executor)
        loop = asyncio.get_running_loop()
        retrieved_nodes = await loop.run_in_executor(
            None,
            lambda: self.retriever.retrieve(
                query=question,
                top_k=self.settings.SIMILARITY_TOP_K,
                tenant_id=tenant_id,
            ),
        )
        reranked_nodes = await loop.run_in_executor(
            None,
            lambda: self.reranker.rerank(
                query=question,
                nodes=retrieved_nodes,
                top_n=self.settings.RERANK_TOP_N,
            ),
        )

        messages = self._build_messages(question, reranked_nodes, chat_history)

        try:
            response = await self.llm.astream_chat(messages)
            async for chunk in response:
                delta = chunk.delta
                if delta:
                    yield delta
        except Exception as exc:
            logger.error("Streaming LLM call failed: %s", exc, exc_info=True)
            yield ("I encountered an error while generating the answer. Please try again later.")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_messages(
        self,
        question: str,
        context_nodes: list,
        chat_history: list[dict[str, str]] | None = None,
    ) -> list[ChatMessage]:
        """Assemble the chat messages list for the LLM.

        Args:
            question: Current user question.
            context_nodes: Reranked nodes to include as context.
            chat_history: Optional prior conversation turns.

        Returns:
            Ordered list of :class:`ChatMessage` objects.
        """
        messages: list[ChatMessage] = [
            ChatMessage(role=MessageRole.SYSTEM, content=_SYSTEM_PROMPT),
        ]

        # Inject chat history
        if chat_history:
            for turn in chat_history:
                role = MessageRole.USER if turn.get("role") == "user" else MessageRole.ASSISTANT
                messages.append(ChatMessage(role=role, content=turn.get("content", "")))

        # Build context block
        context_parts: list[str] = []
        for idx, node in enumerate(context_nodes, start=1):
            source = node.node.metadata.get("source", "unknown")
            page = node.node.metadata.get("page_number", "?")
            snippet = node.node.get_content()
            context_parts.append(f"[Excerpt {idx} | Source: {source}, Page: {page}]\n{snippet}")
        context_block = "\n\n---\n\n".join(context_parts)

        user_content = f"Context:\n{context_block}\n\nQuestion: {question}"
        messages.append(ChatMessage(role=MessageRole.USER, content=user_content))

        return messages

    @staticmethod
    def _extract_sources(nodes: list) -> list[SourceCitation]:
        """Extract source citations from reranked nodes."""
        sources: list[SourceCitation] = []
        for nws in nodes:
            sources.append(
                SourceCitation(
                    text=nws.node.get_content()[:300],
                    source=nws.node.metadata.get("source", "unknown"),
                    page=nws.node.metadata.get("page_number"),
                    score=float(nws.score or 0.0),
                )
            )
        return sources

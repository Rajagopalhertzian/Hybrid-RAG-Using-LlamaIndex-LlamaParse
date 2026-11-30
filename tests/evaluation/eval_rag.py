"""RAG Evaluation Harness: Recall@K, MRR, and Answer Token F1 / Exact Match.

Run directly with:
    python -m tests.evaluation.eval_rag
"""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from llama_index.core.schema import Document

from src.core.chunker import SemanticChunker
from src.core.retriever import HybridRetriever


@dataclass
class EvalCase:
    """Single golden Q&A evaluation example."""

    question: str
    expected_answer: str
    relevant_doc_id: str


def _normalize_text(text: str) -> list[str]:
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return [tok for tok in re.split(r"\s+", text.strip()) if tok]


def compute_f1(prediction: str, ground_truth: str) -> float:
    """Token-level F1 score between predicted and expected answers."""
    pred_tokens = _normalize_text(prediction)
    truth_tokens = _normalize_text(ground_truth)
    if not pred_tokens or not truth_tokens:
        return float(pred_tokens == truth_tokens)
    common = Counter(pred_tokens) & Counter(truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(truth_tokens)
    return 2 * precision * recall / (precision + recall)


def recall_at_k(retrieved_doc_ids: Sequence[str], relevant_doc_id: str, k: int) -> float:
    """Return 1.0 if ``relevant_doc_id`` appears in the top-k retrieved docs."""
    return 1.0 if relevant_doc_id in retrieved_doc_ids[:k] else 0.0


def reciprocal_rank(retrieved_doc_ids: Sequence[str], relevant_doc_id: str) -> float:
    """Return 1 / rank of the first relevant result, or 0.0 if absent."""
    for idx, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id == relevant_doc_id:
            return 1.0 / idx
    return 0.0


def evaluate_bm25_retrieval(
    corpus_docs: Iterable[Document],
    eval_cases: Sequence[EvalCase],
    k: int = 3,
) -> dict[str, float]:
    """Evaluate retrieval Recall@K and MRR over sample policy documents."""
    chunker = SemanticChunker(chunk_size=300, chunk_overlap=40)
    nodes = chunker.chunk_documents(list(corpus_docs))
    retriever = HybridRetriever()
    retriever.build_bm25_index(nodes)

    recalls: list[float] = []
    mrrs: list[float] = []

    for case in eval_cases:
        results = retriever._bm25_retrieve(case.question, top_k=k)
        doc_ids = [r.node.metadata.get("doc_id", "") for r in results]
        recalls.append(recall_at_k(doc_ids, case.relevant_doc_id, k))
        mrrs.append(reciprocal_rank(doc_ids, case.relevant_doc_id))

    return {
        f"recall@{k}": round(sum(recalls) / len(recalls), 4),
        "mrr": round(sum(mrrs) / len(mrrs), 4),
        "num_cases": float(len(eval_cases)),
    }


def test_evaluation_metrics_and_policy_benchmark() -> None:
    """Verify evaluation metrics on the included sample policy documents."""
    docs = [
        Document(
            text="Domestic Travel: Up to $75 USD per day for meals. Standard hotel cap is $220 USD per night.",
            metadata={"doc_id": "travel_policy", "source": "company_travel_policy.md"},
        ),
        Document(
            text="Full-time engineers receive a $1,500 home-office stipend and 20 days of PTO in years 1-3.",
            metadata={"doc_id": "handbook", "source": "employee_handbook.md"},
        ),
    ]
    cases = [
        EvalCase(
            question="What is the daily domestic meal allowance?",
            expected_answer="$75 USD per day",
            relevant_doc_id="travel_policy",
        ),
        EvalCase(
            question="How much is the home-office equipment stipend?",
            expected_answer="$1,500",
            relevant_doc_id="handbook",
        ),
    ]
    metrics = evaluate_bm25_retrieval(docs, cases, k=2)
    assert metrics["recall@2"] == 1.0
    assert metrics["mrr"] == 1.0
    assert compute_f1("$75 USD per day", "$75 USD per day") == 1.0


if __name__ == "__main__":
    docs = [
        Document(
            text="Domestic Travel: Up to $75 USD per day for meals. Standard hotel cap is $220 USD per night.",
            metadata={"doc_id": "travel_policy", "source": "company_travel_policy.md"},
        ),
        Document(
            text="Full-time engineers receive a $1,500 home-office stipend and 20 days of PTO in years 1-3.",
            metadata={"doc_id": "handbook", "source": "employee_handbook.md"},
        ),
    ]
    cases = [
        EvalCase("What is the daily meal allowance?", "$75 USD per day", "travel_policy"),
        EvalCase("How much is the home-office stipend?", "$1,500", "handbook"),
    ]
    print("Evaluation results:", evaluate_bm25_retrieval(docs, cases, k=2))

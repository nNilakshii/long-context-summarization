"""Embedding-based evaluation metrics for summary quality."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np

try:  # pragma: no cover - optional dependency
    from bert_score import score as bert_score_fn  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    bert_score_fn = None

try:  # pragma: no cover - heavy dependency
    from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    SentenceTransformer = None  # type: ignore


@dataclass(slots=True)
class SummaryEvaluation:
    """Holds similarity scores computed for a single summary pair."""

    bert_score: float
    cosine_similarity: float


def evaluate_summary(generated: str, reference: str) -> SummaryEvaluation:
    """Compute semantic similarity metrics between a generated and reference summary."""

    bert = _compute_bertscore(generated, reference)
    cosine = _compute_cosine_similarity(generated, reference)
    return SummaryEvaluation(bert_score=bert, cosine_similarity=cosine)


def batch_evaluate(
    generated_summaries: Sequence[str],
    reference_summaries: Sequence[str],
) -> Dict[int, SummaryEvaluation]:
    """Evaluate multiple summaries at once, returning indexed results."""

    if len(generated_summaries) != len(reference_summaries):
        raise ValueError("Generated and reference summary counts must match.")

    results: Dict[int, SummaryEvaluation] = {}
    for index, (generated, reference) in enumerate(zip(generated_summaries, reference_summaries)):
        results[index] = evaluate_summary(generated, reference)
    return results


def _compute_bertscore(candidate: str, reference: str) -> float:
    if not candidate or not reference:
        return 0.0

    if bert_score_fn is None:
        return _token_overlap_score(candidate, reference)

    try:
        _, _, f1 = bert_score_fn([candidate], [reference], lang="en", rescale_with_baseline=True)
        return float(f1[0].item())
    except Exception:  # noqa: BLE001 - best effort fallback
        return _token_overlap_score(candidate, reference)


_EMBEDDER: "SentenceTransformer | None" = None


def _get_embedder() -> "SentenceTransformer | None":
    global _EMBEDDER
    if SentenceTransformer is None:
        return None
    if _EMBEDDER is not None:
        return _EMBEDDER
    try:
        _EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:  # noqa: BLE001 - inference fallback
        _EMBEDDER = None
    return _EMBEDDER


def _compute_cosine_similarity(candidate: str, reference: str) -> float:
    if not candidate or not reference:
        return 0.0

    embedder = _get_embedder()
    if embedder is None:
        return _token_overlap_score(candidate, reference)

    try:
        embeddings = embedder.encode([candidate, reference], convert_to_tensor=False, normalize_embeddings=True)
    except Exception:  # noqa: BLE001 - fallback in absence of runtime deps
        return _token_overlap_score(candidate, reference)

    vector_a, vector_b = embeddings
    return float(np.clip(np.dot(vector_a, vector_b), -1.0, 1.0))


def _token_overlap_score(candidate: str, reference: str) -> float:
    candidate_tokens = set(candidate.lower().split())
    reference_tokens = set(reference.lower().split())
    if not candidate_tokens or not reference_tokens:
        return 0.0
    intersection = candidate_tokens & reference_tokens
    union = candidate_tokens | reference_tokens
    return len(intersection) / len(union)

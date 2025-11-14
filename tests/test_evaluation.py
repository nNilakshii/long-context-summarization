"""Tests for evaluation metrics with and without optional dependencies."""

from long_context_summarization.evaluation import metrics


def test_evaluate_summary_returns_scores() -> None:
    # Force heuristic path to avoid heavy model downloads during tests.
    metrics.bert_score_fn = None
    metrics._EMBEDDER = None
    metrics.SentenceTransformer = None

    result = metrics.evaluate_summary("return x", "return x")

    assert 0.0 <= result.bert_score <= 1.0
    assert 0.0 <= result.cosine_similarity <= 1.0


def test_batch_evaluate_alignment() -> None:
    metrics.bert_score_fn = None
    metrics._EMBEDDER = None
    metrics.SentenceTransformer = None

    generated = ["compute sum", "return product"]
    reference = ["compute sum", "return quotient"]

    results = metrics.batch_evaluate(generated, reference)

    assert len(results) == 2
    assert results[0].bert_score >= results[1].bert_score

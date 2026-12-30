from __future__ import annotations

from rt_speech.store.search import make_snippet, rrf_fuse, to_fts_query


def test_fts_query_quotes_every_term() -> None:
    assert to_fts_query("payment failed") == '"payment" OR "failed"'


def test_fts_query_dedupes_and_drops_punctuation() -> None:
    assert to_fts_query('ship ship "ship"!') == '"ship"'


def test_fts_query_of_stopwords_is_not_empty() -> None:
    # Stopwords are kept: dropping them silently changes recall, and FTS handles them.
    assert to_fts_query("the payment") == '"the" OR "payment"'


def test_fts_query_of_pure_punctuation_is_empty() -> None:
    assert to_fts_query("?!...") == ""


def test_rrf_prefers_items_found_by_both_retrievers() -> None:
    fused = rrf_fuse([[10, 20, 30], [20, 30, 40]], k=60)
    order = [item for item, _ in fused]
    assert order.index(20) < order.index(10)
    assert order.index(30) < order.index(40)


def test_rrf_is_monotonic_in_rank() -> None:
    fused = dict(rrf_fuse([[5, 6, 7]], k=60))
    assert fused[5] > fused[6] > fused[7]


def test_rrf_rejects_invalid_k() -> None:
    import pytest

    with pytest.raises(ValueError):
        rrf_fuse([[1]], k=0)


def test_rrf_handles_empty_lists() -> None:
    assert rrf_fuse([[], []]) == []


def test_snippet_centres_on_first_match() -> None:
    text = "a" * 400 + " payment failed " + "b" * 400
    snippet = make_snippet(text, "payment", width=80)
    assert "payment" in snippet
    assert snippet.startswith("…") and snippet.endswith("…")
    assert len(snippet) <= 82


def test_snippet_falls_back_to_head_when_no_match() -> None:
    snippet = make_snippet("x" * 400, "zebra", width=50)
    assert snippet.startswith("x")
    assert snippet.endswith("…")


def test_snippet_of_empty_text() -> None:
    assert make_snippet("", "anything") == ""

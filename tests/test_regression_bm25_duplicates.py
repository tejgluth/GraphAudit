from graphaudit.core import BM25


def test_bm25_does_not_double_count_repeated_query_terms():
    index = BM25([["cache", "view"], ["other"]])
    assert index.score("cache cache") == index.score("cache")

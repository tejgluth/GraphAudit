import inspect
import random
from collections import Counter

import pytest

from graphaudit.core import BM25, Retriever, diffuse, import_graph, protect, rewire, rrf, source_path


def test_known_localization_control():
    files = {"pkg/cache.py": "def evict_cache():\n    return 'cache expiry eviction'\n", "pkg/view.py": "from .cache import evict_cache\ndef render():\n    evict_cache()\n", "pkg/unrelated.py": "def multiply(x, y):\n    return x*y\n"}
    r = Retriever(files)
    assert r.ranked("cache expiry eviction")["chunk_bm25"][0] == "pkg/cache.py"
    assert r.edges == [(0, 2)]  # sorted paths: cache, unrelated, view


def test_relative_imports_and_package_init():
    files = {"src/pkg/__init__.py": "from .core import f\n", "src/pkg/core.py": "def f(): pass\n", "src/pkg/sub/use.py": "from ..core import f\n", "src/pkg/sub/local.py": "from .use import thing\n"}
    edges, diag = import_graph(files)
    assert (0, 1) in edges
    assert (1, 3) in edges
    assert (2, 3) in edges
    assert not diag["parse_failures"]


def test_rewiring_preserves_vertex_degrees_and_is_not_noop():
    edges = [(i, (i+1) % 20) for i in range(20)]
    edges = sorted({tuple(sorted(e)) for e in edges})
    corrupted, diag = rewire(edges, 11)
    assert Counter(x for e in edges for x in e) == Counter(x for e in corrupted for x in e)
    assert len(corrupted) == len(edges) == len(set(corrupted))
    assert all(a != b for a, b in corrupted)
    assert corrupted == rewire(edges, 11)[0]
    assert diag["swaps"] > 0 and diag["edge_overlap"] < 1


def test_protection_guarantee_arbitrary_graph_order():
    rng = random.Random(8)
    lex = list(range(100))
    for _ in range(100):
        graph = rng.sample(lex, len(lex))
        for m in (0, 1, 3, 5, 10):
            result = protect(lex, graph, m)
            assert len(result) == 10 and len(set(result)) == 10
            assert result[:m] == lex[:m]
            assert set(lex[:m]) <= set(result)


def test_empty_graph_and_probability_conservation():
    scores = diffuse([3., 2., 1.], [], [0, 1])
    assert abs(sum(scores) - 1) < 1e-10
    assert scores[0] > scores[1] > scores[2]
    assert abs(sum(diffuse([3., 2., 1.], [(0, 2)], [0, 1])) - 1) < 1e-10


def test_ranking_cannot_accept_gold_and_query_has_no_side_effects():
    files = {"a.py": "value = 1\n", "b.py": "import a\n"}
    r = Retriever(files)
    before = dict(files)
    assert r.ranked("value") == r.ranked("value")
    assert files == before
    assert set(inspect.signature(r.ranked).parameters) == {"query", "edges"}


def test_source_filter_excludes_evaluation_artifacts():
    for p in ("tests/test_a.py", "pkg/testing/helpers.py", "docs/example.py", "setup.py", "pkg/a_test.py", "conftest.py"):
        assert not source_path(p)
    assert source_path("src/pkg/base.py")
    assert source_path("django/db/migrations/autodetector.py")


def test_bm25_empty_query_is_deterministic():
    assert BM25([["cache"], ["view"]]).score("") == [0., 0.]


def test_lib_layout_resolves_absolute_package_imports():
    files = {"lib/plot/__init__.py": "", "lib/plot/core.py": "import plot.util\n", "lib/plot/util.py": "value = 1\n"}
    edges, _ = import_graph(files)
    assert (1, 2) in edges


def test_rrf_ignores_zero_graph_scores_and_breaks_ties_lexically():
    lex = [0, 1, 2, 3]
    # Node 3 is ranked first by the graph but has no graph mass, so it gets no bonus.
    assert rrf(lex, [3, 2, 1, 0], [0., 0., 0., 0.]) == lex
    # Node 2 gains enough from the graph to pass node 1; 0 and 1 stay in lexical order.
    assert rrf(lex, [2, 0, 1, 3], [.1, .1, .5, 0.])[:3] == [0, 2, 1]


def test_protect_rejects_prefix_outside_budget():
    for prefix in (-1, 11):
        with pytest.raises(ValueError):
            protect(list(range(20)), list(range(20)), prefix)


def test_rewire_leaves_unswappable_graph_unchanged():
    edges, diag = rewire([(0, 1)], 3)
    assert edges == [(0, 1)] and diag["swaps"] == 0 and diag["edge_overlap"] == 1

"""Retrieval has no access to reference patches or evaluation labels."""
from __future__ import annotations

import ast
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import PurePosixPath

STOP = set("a an the this that these those is are was were be been being to of for in on at by with as and or not if else from import def class return self true false none i it we you can should would have has had do does did when then than but so my me our your using use used also only".split())


def tokens(text: str) -> list[str]:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return [t for t in re.findall(r"[a-zA-Z][a-zA-Z0-9]*", text.lower()) if len(t) > 1 and t not in STOP]


def source_path(path: str) -> bool:
    p = PurePosixPath(path)
    excluded = {"tests", "test", "testing", "docs", "doc", "examples", "example", "benchmarks", "benchmark", "vendor", "vendored", ".git", "__pycache__"}
    return (p.suffix == ".py" and not any(s.lower() in excluded for s in p.parts)
            and not p.name.startswith("test_") and not p.name.endswith("_test.py")
            and p.name not in {"setup.py", "conftest.py"})


class BM25:
    def __init__(self, documents: list[list[str]], k1: float = 1.2, b: float = .75):
        self.n = len(documents)
        self.lengths = [len(d) for d in documents]
        self.avg = sum(self.lengths) / max(1, self.n)
        self.postings = defaultdict(list)
        self.k1, self.b = k1, b
        for i, doc in enumerate(documents):
            for term, tf in Counter(doc).items():
                self.postings[term].append((i, tf))

    def score(self, query: str) -> list[float]:
        scores = [0.] * self.n
        # Binary query terms avoid repeated stack-trace tokens dominating.
        for term in sorted(set(tokens(query))):
            postings = self.postings.get(term, ())
            idf = math.log(1 + (self.n - len(postings) + .5) / (len(postings) + .5))
            for i, tf in postings:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / max(1, self.avg))
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return scores


def order(scores: list[float], paths: list[str]) -> list[int]:
    return sorted(range(len(paths)), key=lambda i: (-scores[i], paths[i]))


def module_name(path: str, source_paths: set[str] | None = None) -> str:
    if source_paths is not None:
        p = PurePosixPath(path)
        parent = p.parent
        while str(parent / "__init__.py") in source_paths:
            parent = parent.parent
        if parent != p.parent:
            path = str(p.relative_to(parent))
    p = path.removesuffix(".py").replace("/", ".")
    if p.endswith(".__init__"):
        p = p[:-9]
    return p.removeprefix("src.")


def import_graph(files: dict[str, str]) -> tuple[list[tuple[int, int]], dict]:
    """Undirected file dependencies from statically resolved local imports only.

    Exact module and imported-submodule edges are retained; no suffix guessing,
    name-only call edges, or traversal into third-party packages.
    """
    paths = sorted(files)
    source_paths = set(paths)
    names_by_path = {path: module_name(path, source_paths) for path in paths}
    mods = defaultdict(list)
    for i, path in enumerate(paths):
        mods[names_by_path[path]].append(i)
    edges = set()
    failures = []
    unresolved = 0
    for i, path in enumerate(paths):
        try:
            tree = ast.parse(files[path])
        except (SyntaxError, ValueError, RecursionError):
            failures.append(path)
            continue
        own = names_by_path[path]
        package = own if path.endswith("/__init__.py") else own.rpartition(".")[0]
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    bits = package.split(".") if package else []
                    if node.level > len(bits):
                        continue
                    prefix = bits[:len(bits) - node.level + 1]
                    target = ".".join(prefix + ([node.module] if node.module else []))
                else:
                    target = node.module or ""
                names = [target] + [f"{target}.{a.name}".strip(".") for a in node.names if a.name != "*"]
            for name in names:
                if name not in mods:
                    unresolved += 1
                for j in mods.get(name, ()):
                    if i != j:
                        edges.add(tuple(sorted((i, j))))
    return sorted(edges), {"parse_failures": failures, "unresolved_import_targets": unresolved, "nodes": len(paths), "edges": len(edges), "ambiguous_modules": sum(len(v) > 1 for v in mods.values())}


def rewire(edges: list[tuple[int, int]], seed: int, factor: int = 10) -> tuple[list[tuple[int, int]], dict]:
    """Double-edge swaps preserve every vertex degree; reject loops/duplicates."""
    rng = random.Random(seed)
    current = sorted(set(edges))
    seen = set(current)
    target = factor * len(current)
    swaps, attempts = 0, 0
    if len(current) > 1:
        while swaps < target and attempts < max(100, target * 20):
            attempts += 1
            i, j = rng.sample(range(len(current)), 2)
            a, b = current[i]
            c, d = current[j]
            if rng.random() < .5:
                c, d = d, c
            if len({a, b, c, d}) < 4:
                continue
            e1, e2 = tuple(sorted((a, d))), tuple(sorted((c, b)))
            if e1 in seen or e2 in seen:
                continue
            seen.remove(current[i]); seen.remove(current[j])
            seen.add(e1); seen.add(e2)
            current[i], current[j] = e1, e2
            swaps += 1
    original = set(edges)
    return sorted(seen), {"swaps": swaps, "attempts": attempts, "edge_overlap": len(original & seen) / max(1, len(original)), "target_swaps": target}


def diffuse(scores: list[float], edges: list[tuple[int, int]], seeds: list[int], steps: int = 12, restart: float = .5) -> list[float]:
    n = len(scores)
    prior = [0.] * n
    total = sum(max(0, scores[i]) for i in seeds)
    if total <= 0:
        return prior
    for i in seeds:
        prior[i] = max(0, scores[i]) / total
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b); adj[b].append(a)
    state = prior[:]
    for _ in range(steps):
        new = [restart * v for v in prior]
        dangling = 0.
        for i, neighbors in enumerate(adj):
            mass = (1 - restart) * state[i]
            if neighbors:
                for j in neighbors:
                    new[j] += mass / len(neighbors)
            else:
                dangling += mass
        state = [v + dangling * p for v, p in zip(new, prior)]
    return state


def rrf(lexical: list[int], graph: list[int], graph_scores: list[float], constant: int = 60) -> list[int]:
    position = {v: rank for rank, v in enumerate(lexical)}
    score = {v: 1 / (constant + rank + 1) for v, rank in position.items()}
    for rank, v in enumerate(graph):
        if graph_scores[v] > 0:
            score[v] += 1 / (constant + rank + 1)
    # Lexical rank breaks ties so equal fused scores stay deterministic.
    return sorted(lexical, key=lambda v: (-score[v], position[v]))


def protect(lexical: list[int], graph_fused: list[int], prefix: int, k: int = 10) -> list[int]:
    if prefix < 0 or prefix > k:
        raise ValueError("prefix must be between zero and k")
    retained = lexical[:prefix]
    kept = set(retained)
    return (retained + [i for i in graph_fused if i not in kept])[:k]


class Retriever:
    def __init__(self, files: dict[str, str]):
        self.paths = sorted(files)
        self.files = files
        self.file_index = BM25([tokens(p + "\n" + files[p]) for p in self.paths])
        chunks, self.chunk_files = [], []
        for i, p in enumerate(self.paths):
            lines = files[p].splitlines()
            for start in range(0, max(1, len(lines)), 60):
                chunks.append(tokens(p + "\n" + "\n".join(lines[start:start + 80])))
                self.chunk_files.append(i)
        self.chunk_index = BM25(chunks)
        self.edges, self.diagnostics = import_graph(files)

    def lexical(self, query: str) -> tuple[list[float], list[int], list[int]]:
        file_scores = self.file_index.score(query)
        chunk_scores = [0.] * len(self.paths)
        for score, i in zip(self.chunk_index.score(query), self.chunk_files):
            chunk_scores[i] = max(score, chunk_scores[i])
        return chunk_scores, order(chunk_scores, self.paths), order(file_scores, self.paths)

    def ranked(self, query: str, edges: list[tuple[int, int]] | None = None) -> dict[str, list[str]]:
        scores, lex, file_rank = self.lexical(query)
        graph_scores = diffuse(scores, self.edges if edges is None else edges, lex[:5])
        graph = order(graph_scores, self.paths)
        fused = rrf(lex, graph, graph_scores)
        arms = {"file_bm25": file_rank[:10], "chunk_bm25": lex[:10], "diffusion": graph[:10], "rrf": fused[:10]}
        for prefix in (0, 1, 3, 5, 10):
            arms[f"protected_{prefix}"] = protect(lex, fused, prefix)
        return {name: [self.paths[i] for i in ranking] for name, ranking in arms.items()}

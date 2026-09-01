"""Generate rankings without loading gold patches. Immutable run directory."""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
import pathlib
import platform
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from graphaudit.chains import CorpusLoader, GraphRetriever, graph_variants, langchain_versions
from graphaudit.core import Retriever, rewire

GRAPH_ARMS = ("rrf", "protected_3", "diffusion")


def one_task(task):
    start = time.perf_counter()
    corpus_path = ROOT / "data/corpora" / f"{task['instance_id']}.json.gz"
    if not corpus_path.exists():
        return {"instance_id": task["instance_id"], "repo": task["repo"], "split": task["split"], "error": "source unavailable"}
    files = CorpusLoader(corpus_path, task["base_commit"]).files()
    retriever = Retriever(files)
    indexed = time.perf_counter()
    query = task["problem_statement"]
    rankings = GraphRetriever(index=retriever).all_arms().invoke(query)
    query_seconds = time.perf_counter() - indexed
    diagnostics, edge_sets = {}, {"empty": []}
    for seed in (11, 29, 47):
        edge_sets[f"null_{seed}"], diagnostics[str(seed)] = rewire(retriever.edges, seed)
    rng = random.Random(71)
    edge_sets["drop50"] = [e for e in retriever.edges if rng.random() >= .5]
    for variant, arms in graph_variants(retriever, edge_sets).invoke(query).items():
        for name in GRAPH_ARMS:
            rankings[f"{variant}_{name}"] = arms[name]
    return {"instance_id": task["instance_id"], "repo": task["repo"], "split": task["split"], "base_commit": task["base_commit"], "query_sha256": hashlib.sha256(query.encode()).hexdigest(), "source_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(), "diagnostics": retriever.diagnostics, "null_diagnostics": diagnostics, "candidate_files": retriever.paths, "file_characters": {k: len(v) for k, v in files.items()}, "index_seconds": indexed - start, "query_seconds": query_seconds, "total_seconds": time.perf_counter() - start, "rankings": rankings}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--split", choices=["all", "dev", "evaluation", "confirmation"], default="all")
    args = parser.parse_args()
    dest = ROOT / "results" / args.run
    dest.mkdir(parents=True, exist_ok=False)
    tasks = [json.loads(line) for line in (ROOT / "data/tasks.jsonl").read_text().splitlines()]
    if args.split != "all":
        tasks = [t for t in tasks if t["split"] == args.split]
    source_files = [*sorted((ROOT / "src").rglob("*.py")), pathlib.Path(__file__)]
    code_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
    manifest = {"run": args.run, "python": sys.version, "platform": platform.platform(), "tasks": len(tasks), "split": args.split, "code_hashes": code_hashes, "langchain": langchain_versions(), "task_file_sha256": hashlib.sha256((ROOT / "data/tasks.jsonl").read_bytes()).hexdigest(), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "configuration": {"k": 10, "lexical_seed_files": 5, "restart": .5, "diffusion_steps": 12, "null_seeds": [11, 29, 47], "rrf_constant": 60, "prefixes": [0, 1, 3, 5, 10], "graph": "undirected resolved Python imports", "query": "original problem_statement only"}}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (dest / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    with (dest / "rankings.jsonl").open("w") as stream:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
            jobs = {executor.submit(one_task, t): t for t in tasks}
            for j, future in enumerate(concurrent.futures.as_completed(jobs), 1):
                task = jobs[future]
                try:
                    record = future.result()
                except Exception as exc:
                    record = {"instance_id": task["instance_id"], "repo": task["repo"], "split": task["split"], "error": repr(exc)}
                stream.write(json.dumps(record, sort_keys=True) + "\n"); stream.flush()
                print(f"{j}/{len(tasks)} {task['instance_id']} {record.get('error', 'ok')}", flush=True)
    (dest / "COMPLETE").write_text("Rankings generated without reference patches.\n")


if __name__ == "__main__":
    main()

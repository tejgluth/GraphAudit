"""Post-hoc reference-patch scoring. This module is never imported by retrieval."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import pathlib
import sys
from collections import defaultdict
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from graphaudit.core import source_path


def gold_files(patch):
    # Old paths are the files present at base commit. Added files cannot be
    # retrieved; keep their new names in the denominator and report coverage.
    files = set()
    lines = patch.splitlines()
    for i, line in enumerate(lines[:-1]):
        if line.startswith('--- ') and lines[i + 1].startswith('+++ '):
            old = line[4:].split('\t', 1)[0]
            new = lines[i + 1][4:].split('\t', 1)[0]
            chosen = new if old == '/dev/null' else old
            chosen = chosen.removeprefix('a/').removeprefix('b/')
            if source_path(chosen):
                files.add(chosen)
    return sorted(files)


def metrics(ranking, gold):
    g = set(gold)
    ranks = [i + 1 for i, path in enumerate(ranking) if path in g]
    return {"hit1": float(bool(set(ranking[:1]) & g)), "hit5": float(bool(set(ranking[:10]) & g)), "hit10": float(bool(ranks)), "recall10": len(set(ranking[:10]) & g) / max(1, len(g)), "all10": float(bool(g) and g <= set(ranking[:10])), "mrr10": 1 / min(ranks) if ranks else 0.}


def interval(records, field, comparator=None, repeats=4000):
    """Hierarchical paired bootstrap: repo clusters, then tasks within repo."""
    groups = defaultdict(list)
    for row in records:
        groups[row["repo"]].append(row[field] - row[comparator] if comparator else row[field])
    rng = np.random.default_rng(20261022)
    values = list(groups.values())
    if not values:
        return [None, None]
    samples = []
    for _ in range(repeats):
        repo_means = []
        for index in rng.integers(0, len(values), len(values)):
            group = np.asarray(values[index])
            repo_means.append(float(rng.choice(group, len(group), replace=True).mean()))
        samples.append(np.mean(repo_means))
    return [float(x) for x in np.quantile(samples, [.025, .975])]


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--run", required=True)
    parser.add_argument("--gold-source", default="data/raw/gold.jsonl")
    args = parser.parse_args(); dest = ROOT / "results" / args.run
    assert (dest / "COMPLETE").exists(), "finish generating rankings before scoring"
    source = ROOT / args.gold_source
    gold = {r["instance_id"]: gold_files(r["patch"]) for r in map(json.loads, source.read_text().splitlines())}
    records = [json.loads(line) for line in (dest / "rankings.jsonl").read_text().splitlines()]
    rows, errors, excluded = [], [], []
    for record in records:
        if "error" in record:
            errors.append(record); continue
        if record["instance_id"] not in gold:
            raise KeyError(f"no reference patch for {record['instance_id']} in {args.gold_source}")
        targets = gold[record["instance_id"]]
        if not targets:
            excluded.append({"instance_id": record["instance_id"], "reason": "no production Python reference files"}); continue
        covered = len(set(targets) & set(record["candidate_files"])) / len(targets)
        baseline = metrics(record["rankings"]["chunk_bm25"], targets)
        for arm, rank in record["rankings"].items():
            row = {"instance_id": record["instance_id"], "repo": record["repo"], "split": record["split"], "arm": arm, "gold_files": len(targets), "candidate_coverage": covered, "context_characters": sum(record["file_characters"][p] for p in rank), "query_seconds": record["query_seconds"]}
            row.update(metrics(rank, targets))
            row.update({"baseline_" + k: v for k, v in baseline.items()})
            rows.append(row)
    if not rows:
        raise ValueError(f"No scoreable labels: {len(errors)} run errors, {len(excluded)} excluded tasks")
    with (dest / "per_task.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = {"gold_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "scorer_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(), "selected": len(records), "errors": errors, "excluded": excluded, "splits": {}}
    for split in sorted({r["split"] for r in rows}):
        subset = [r for r in rows if r["split"] == split]
        by_arm = defaultdict(list)
        for r in subset:
            by_arm[r["arm"]].append(r)
        outcomes = {}
        for arm, group in sorted(by_arm.items()):
            repos = defaultdict(list)
            for r in group:
                repos[r["repo"]].append(r)
            keys = ("hit1", "hit5", "hit10", "recall10", "all10", "mrr10", "candidate_coverage", "context_characters")
            macro = {k: float(np.mean([np.mean([x[k] for x in v]) for v in repos.values()])) for k in keys}
            pooled = {k: float(np.mean([r[k] for r in group])) for k in keys}
            outcomes[arm] = {"tasks": len(group), "repos": len(repos), "macro": macro, "pooled": pooled, "recall10_delta_ci95": interval(group, "recall10", "baseline_recall10"), "hit10_wins": sum(r["hit10"] > r["baseline_hit10"] for r in group), "hit10_losses": sum(r["hit10"] < r["baseline_hit10"] for r in group), "per_repo": {repo: {k: float(np.mean([r[k] for r in v])) for k in keys} for repo, v in sorted(repos.items())}}
        summary["splits"][split] = outcomes
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))
    lines = ["# GraphAudit measured results", "", "File localization only. No Gemma inference or patch-resolution result is implied.", "", f"Selected: {len(records)}; preparation/run errors: {len(errors)}; no-production-label exclusions: {len(excluded)}.", ""]
    for split, arms in summary["splits"].items():
        lines += [f"## {split}", "", "| Arm | Tasks | Macro Hit@10 | Macro Recall@10 | Paired Recall delta 95% CI | Hit wins/losses |", "|---|---:|---:|---:|---|---:|"]
        for arm, v in arms.items():
            lo, hi = v["recall10_delta_ci95"]
            lines.append(f"| {arm} | {v['tasks']} | {v['macro']['hit10']:.3f} | {v['macro']['recall10']:.3f} | [{lo:.3f}, {hi:.3f}] | {v['hit10_wins']}/{v['hit10_losses']} |")
        lines += [""]
    (dest / "RESULTS.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

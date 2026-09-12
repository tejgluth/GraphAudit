"""Paired real-vs-null contrasts, corpus coverage, and graph diagnostics."""
import argparse
import csv
import json
import pathlib
from collections import defaultdict
import numpy as np
from score import interval

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--run", required=True)
    args = parser.parse_args(); dest = ROOT / "results" / args.run
    rows = list(csv.DictReader((dest / "per_task.csv").open()))
    grouped = defaultdict(dict)
    for r in rows:
        grouped[r["instance_id"]][r["arm"]] = r
    contrasts = defaultdict(list)
    for arms in grouped.values():
        real = arms["rrf"]
        null = np.mean([float(arms[f"null_{s}_rrf"]["recall10"]) for s in (11, 29, 47)])
        row = {"repo": real["repo"], "value": float(real["recall10"]), "null": float(null)}
        contrasts[real["split"]].append(row)
    out = {}
    for split, rs in contrasts.items():
        repos = defaultdict(list)
        for r in rs:
            repos[r["repo"]].append(r["value"] - r["null"])
        out[split] = {"tasks": len(rs), "macro_real_minus_null": float(np.mean([np.mean(v) for v in repos.values()])), "ci95": interval(rs, "value", "null"), "per_repo": {k: float(np.mean(v)) for k, v in repos.items()}}
    raw = list(map(json.loads, (dest / "rankings.jsonl").read_text().splitlines()))
    overlaps = [r["null_diagnostics"][str(s)]["edge_overlap"] for r in raw if "error" not in r for s in (11, 29, 47)]
    out["diagnostics"] = {"parse_failures": sum(len(r["diagnostics"]["parse_failures"]) for r in raw if "error" not in r), "median_edge_overlap": float(np.median(overlaps)), "min_edge_overlap": float(min(overlaps)), "max_edge_overlap": float(max(overlaps)), "source_tasks": len(raw), "unrandomized_null_graphs": sum(r["null_diagnostics"][str(s)]["swaps"] == 0 for r in raw if "error" not in r for s in (11, 29, 47))}
    (dest / "graph-analysis.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

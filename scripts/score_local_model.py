from __future__ import annotations
import argparse
import csv
import json
import pathlib
from collections import defaultdict
import numpy as np
from score import gold_files, interval

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--run", required=True)
    args = parser.parse_args(); dest = ROOT / "results" / args.run
    if not (dest / "COMPLETE").exists():
        raise SystemExit(f"{args.run} has no COMPLETE marker; finish or recover the model run before scoring")
    gold = {r["instance_id"]: set(gold_files(r["patch"])) for r in map(json.loads, (ROOT / "data/raw/gold.jsonl").read_text().splitlines())}
    records = [json.loads(x) for x in (dest / "responses.jsonl").read_text().splitlines()]
    rows = []
    for r in records:
        try:
            chosen = json.loads(r["response"]["message"]["content"])["file"]
            valid = chosen in r["candidates"]
        except (KeyError, ValueError, TypeError):
            chosen, valid = "", False
        rows.append({"instance_id": r["instance_id"], "repo": r["repo"], "arm": r["arm"], "choice": chosen, "valid": valid, "hit1": float(valid and chosen in gold[r["instance_id"]]), "oracle_hit10": float(bool(set(r["candidates"]) & gold[r["instance_id"]])), "prompt_tokens": r.get("response", {}).get("prompt_eval_count", 0), "output_tokens": r.get("response", {}).get("eval_count", 0), "reused": "reused_from" in r, "error": r.get("error", "")})
    baseline = {r["instance_id"]: r["hit1"] for r in rows if r["arm"] == "chunk_bm25"}
    for r in rows:
        r["baseline_hit1"] = baseline[r["instance_id"]]
    with (dest / "per_task.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = {"requests": len(records), "inference_calls": sum("reused_from" not in r for r in records), "unique_prompts": len({r["prompt_sha256"] for r in records}), "arms": {}}
    for arm in sorted({r["arm"] for r in rows}):
        group = [r for r in rows if r["arm"] == arm]
        by_repo = defaultdict(list)
        for r in group:
            by_repo[r["repo"]].append(r)
        v = {"tasks": len(group), "pooled_hit1": np.mean([r["hit1"] for r in group]).item(), "macro_hit1": np.mean([np.mean([r["hit1"] for r in rs]) for rs in by_repo.values()]).item(), "oracle_hit10": np.mean([r["oracle_hit10"] for r in group]).item(), "invalid": sum(not r["valid"] for r in group), "median_prompt_tokens": float(np.median([r["prompt_tokens"] for r in group])), "paired_macro_delta_ci95": interval(group, "hit1", "baseline_hit1"), "wins": sum(r["hit1"] > r["baseline_hit1"] for r in group), "losses": sum(r["hit1"] < r["baseline_hit1"] for r in group), "per_repo": {repo: float(np.mean([r["hit1"] for r in rs])) for repo, rs in sorted(by_repo.items())}}
        summary["arms"][arm] = v
    lexical_file=ROOT/'results/E001-import-graph/per_task.csv'
    if lexical_file.exists():
        controls={r['instance_id']:float(r['hit1']) for r in csv.DictReader(lexical_file.open()) if r['split']=='evaluation' and r['arm']=='chunk_bm25'}
        group=[dict(r,search_hit1=controls[r['instance_id']]) for r in rows if r['arm']=='chunk_bm25']
        repos=defaultdict(list)
        for r in group:repos[r['repo']].append(r['search_hit1'])
        summary['search_rank1_control']={'macro_hit1':float(np.mean([np.mean(v) for v in repos.values()])), 'pooled_hit1':float(np.mean([r['search_hit1'] for r in group])), 'model_minus_search_ci95':interval(group,'hit1','search_hit1'), 'model_wins':sum(r['hit1']>r['search_hit1'] for r in group), 'model_losses':sum(r['hit1']<r['search_hit1'] for r in group)}
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

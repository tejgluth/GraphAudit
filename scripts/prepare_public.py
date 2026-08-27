"""Fetch public task rows and exact-commit source. Never execute fetched code."""
from __future__ import annotations
import argparse
import concurrent.futures
import gzip
import hashlib
import io
import inspect
import json
import pathlib
import sys
import tarfile
import time
import urllib.request
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from graphaudit.core import source_path


def fetch(url, attempts=4):
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "GraphAudit-research/0.1"}), timeout=180) as r:
                return r.read()
        except Exception:
            if attempt + 1 == attempts:
                raise
            time.sleep(2 ** attempt)


def prepare_task(task):
    corpus_dir = ROOT / "data/corpora"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    dest = corpus_dir / f"{task['instance_id']}.json.gz"
    policy_sha256 = hashlib.sha256(inspect.getsource(source_path).encode()).hexdigest()
    if dest.exists():
        existing = json.loads(gzip.decompress(dest.read_bytes()))
        if existing["base_commit"] == task["base_commit"] and existing.get('source_policy_sha256') == policy_sha256:
            return {k: v for k, v in existing.items() if k != "files"}
        if existing["base_commit"] != task["base_commit"]:
            raise ValueError(f"cached source for {task['instance_id']} is at {existing['base_commit']}, expected {task['base_commit']}")
    url = f"https://codeload.github.com/{task['repo']}/tar.gz/{task['base_commit']}"
    blob = fetch(url)
    files, skipped = {}, []
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
        for member in archive:
            path = member.name.partition("/")[2]
            if not member.isfile() or not source_path(path):
                continue
            if member.size > 2_000_000:
                skipped.append(path)
                continue
            content = archive.extractfile(member).read()
            try:
                files[path] = content.decode("utf-8")
            except UnicodeDecodeError:
                skipped.append(path)
    hashes = {p: hashlib.sha256(s.encode()).hexdigest() for p, s in sorted(files.items())}
    record = {"instance_id": task["instance_id"], "repo": task["repo"], "base_commit": task["base_commit"], "source_url": url, "archive_sha256": hashlib.sha256(blob).hexdigest(), "archive_bytes": len(blob), "source_policy_sha256": policy_sha256, "file_hashes": hashes, "skipped": skipped, "files": files}
    temp = dest.with_suffix(".tmp")
    temp.write_bytes(gzip.compress(json.dumps(record, sort_keys=True).encode(), mtime=0))
    temp.replace(dest)
    return {k: v for k, v in record.items() if k != "files"}


def main():
    import pyarrow.parquet as pq
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-repo", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    pilot_file = ROOT / "data/pilot-ids.json"
    pilot_ids = set(json.loads(pilot_file.read_text())) if pilot_file.exists() else None
    raw = ROOT / "data/raw"; raw.mkdir(parents=True, exist_ok=True)
    info = json.loads(fetch("https://huggingface.co/api/datasets/princeton-nlp/SWE-bench_Lite"))
    revision = info["sha"]
    dest = raw / f"swe-bench-lite-{revision}.parquet"
    if not dest.exists():
        dest.write_bytes(fetch(f"https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite/resolve/{revision}/data/test-00000-of-00001.parquet"))
    groups = defaultdict(list)
    for row in pq.read_table(dest).to_pylist():
        groups[row["repo"]].append(row)
    tasks = []
    for repo, rows in sorted(groups.items()):
        ordered = sorted(rows, key=lambda x: hashlib.sha256(("graphaudit-v1" + x["instance_id"]).encode()).hexdigest())
        for j, row in enumerate(ordered[:args.per_repo]):
            split = "dev" if j < 2 else "evaluation"
            if pilot_ids is not None and row["instance_id"] not in pilot_ids:
                split = "confirmation"
            tasks.append({"instance_id": row["instance_id"], "repo": row["repo"], "base_commit": row["base_commit"], "problem_statement": row["problem_statement"], "split": split})
    public = ROOT / "data/tasks.jsonl"
    public.write_text("".join(json.dumps(t) + "\n" for t in tasks))
    # Gold labels live separately; retrieval APIs cannot accept these fields.
    selected = {x["instance_id"] for x in tasks}
    gold = [{"instance_id": r["instance_id"], "patch": r["patch"]} for rows in groups.values() for r in rows if r["instance_id"] in selected]
    (raw / "gold.jsonl").write_text("".join(json.dumps(r) + "\n" for r in gold))
    manifest = {"dataset": "princeton-nlp/SWE-bench_Lite", "revision": revision, "parquet_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(), "selection": "sha256('graphaudit-v1' + instance_id), first N per repo", "per_repo_cap": args.per_repo, "tasks": len(tasks), "repositories": len(groups), "selected_ids": [t["instance_id"] for t in tasks]}
    (ROOT / "data/manifest.json").write_text(json.dumps(manifest, indent=2))
    records, errors = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        jobs = {executor.submit(prepare_task, t): t for t in tasks}
        for future in concurrent.futures.as_completed(jobs):
            task = jobs[future]
            try:
                record = future.result(); records.append(record)
                print(f"{len(records)}/{len(tasks)} {task['instance_id']} files={len(record['file_hashes'])}", flush=True)
            except Exception as exc:
                errors.append({"instance_id": task["instance_id"], "error": str(exc)})
                print(f"ERROR {task['instance_id']} {exc}", flush=True)
    (ROOT / "data/source-manifest.json").write_text(json.dumps(sorted(records, key=lambda x: x["instance_id"]), indent=2))
    (ROOT / "data/preparation-errors.json").write_text(json.dumps(errors, indent=2))
    if errors:
        raise SystemExit("Some selected tasks could not be prepared; exclusions are recorded.")


if __name__ == "__main__":
    main()

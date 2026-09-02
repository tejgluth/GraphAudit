from __future__ import annotations
import argparse
import hashlib
import json
import pathlib
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from graphaudit.chains import SELECT_FILE, CorpusLoader, file_choice_chain, langchain_versions
from graphaudit.core import BM25, tokens

BASE = "http://127.0.0.1:11434"
MODEL = "gemma4:latest"


def request(route):
    return json.load(urllib.request.urlopen(BASE + route, timeout=300))


def gemma():
    for model in request("/api/tags")["models"]:
        if model["name"] == MODEL:
            return model
    raise RuntimeError(f"{MODEL} is not installed in the Ollama server at {BASE}")


def choose(prompt, paths, options):
    return file_choice_chain(MODEL, BASE, paths, options).invoke(prompt)


def excerpt(source, query):
    lines = source.splitlines()
    windows = ["\n".join(lines[i:i+80]) for i in range(0, max(1, len(lines)), 60)]
    scores = BM25([tokens(s) for s in windows]).score(query)
    index = max(range(len(windows)), key=lambda j: (scores[j], -j))
    return {"start_line": 1 + 60 * index, "text": windows[index][:1400], "truncated": len(windows[index]) > 1400}


def build_prompt(task, paths, files):
    paths = sorted(paths, key=lambda p: hashlib.sha256((task["instance_id"] + p).encode()).hexdigest())
    query = task["problem_statement"][:10000]
    entries = [{"file": p, **excerpt(files[p], query)} for p in paths]
    prompt = SELECT_FILE.format(issue=query, excerpts=json.dumps(entries, ensure_ascii=False))
    return prompt, paths


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--run", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    dest = ROOT / "results" / args.run
    dest.mkdir(parents=True, exist_ok=args.resume)
    model = gemma()
    tasks = {t["instance_id"]: t for t in map(json.loads, (ROOT / "results/E001-import-graph/tasks.jsonl").read_text().splitlines())}
    records = [r for r in map(json.loads, (ROOT / "results/E001-import-graph/rankings.jsonl").read_text().splitlines()) if r["split"] == "evaluation"]
    records.sort(key=lambda r: hashlib.sha256(("model-v1" + r["instance_id"]).encode()).hexdigest())
    if args.limit:
        records = records[:args.limit]
    manifest = {"model": model, "ollama": request("/api/version"), "script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(), "tasks": [r["instance_id"] for r in records], "options": {"temperature": 0, "seed": 42, "num_ctx": 16384, "num_predict": 128}, "think": False, "langchain": langchain_versions()}
    manifest_file = dest / "manifest.json"
    if manifest_file.exists():
        previous = json.loads(manifest_file.read_text())
        for key in ("script_sha256", "tasks", "options"):
            assert previous[key] == manifest[key], f"resume mismatch: {key}"
        assert previous["model"]["digest"] == model["digest"], "model digest changed"
    else:
        manifest_file.write_text(json.dumps(manifest, indent=2))
    output = dest / "responses.jsonl"
    done, cache = set(), {}
    if output.exists():
        for row in map(json.loads, output.read_text().splitlines()):
            done.add((row["instance_id"], row["arm"]))
            if "response" in row:
                cache[row["prompt_sha256"]] = row
    with output.open("a") as stream:
        for index, record in enumerate(records, 1):
            task = tasks[record["instance_id"]]
            files = CorpusLoader(ROOT / "data/corpora" / f"{task['instance_id']}.json.gz").files()
            arms = sorted(["chunk_bm25", "rrf", "null_11_rrf"], key=lambda a: hashlib.sha256((task["instance_id"] + a).encode()).hexdigest())
            for arm in arms:
                if (task["instance_id"], arm) in done:
                    continue
                prompt, paths = build_prompt(task, record["rankings"][arm], files)
                digest = hashlib.sha256(prompt.encode()).hexdigest()
                row = {"instance_id": task["instance_id"], "repo": task["repo"], "arm": arm, "candidates": paths, "prompt_sha256": digest, "prompt": prompt}
                if digest in cache:
                    row["response"] = cache[digest]["response"]
                    row["reused_from"] = {"instance_id": cache[digest]["instance_id"], "arm": cache[digest]["arm"]}
                else:
                    try:
                        row["response"] = choose(prompt, paths, manifest["options"])
                    except Exception as exc:
                        row["error"] = str(exc)
                if "response" in row:
                    cache[digest] = row
                stream.write(json.dumps(row, ensure_ascii=False) + "\n"); stream.flush()
                print(f"{index}/{len(records)} {task['instance_id']} {arm} {'reuse' if 'reused_from' in row else row.get('error', 'inferred')}", flush=True)
    (dest / "COMPLETE").write_text("All prespecified requests recorded. Errors remain in the denominator.\n")


if __name__ == "__main__":
    main()

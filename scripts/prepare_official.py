from __future__ import annotations
import concurrent.futures
import json
import pathlib
import subprocess
from prepare_public import prepare_task
from run_official import graph_filename

ROOT = pathlib.Path(__file__).resolve().parents[1]


def one(task):
    prepared = prepare_task(task)
    name = graph_filename(task)
    dest = ROOT / 'data/official/graphs' / name
    if not dest.exists():
        result = subprocess.run([str(ROOT / '.venv/bin/kaggle'), 'competitions', 'download', '-c', 'gemma-4-developer-agent', '-f', 'graphs/' + name, '-p', str(ROOT / 'data/official'), '-q'], capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"failed to download graph {name} for {task['instance_id']}: {result.stderr}{result.stdout}")
    if not dest.exists():
        raise RuntimeError(f"graph {name} missing after download for {task['instance_id']}")
    return {'instance_id': task['instance_id'], 'source_sha256': prepared['archive_sha256'], 'graph': str(dest.relative_to(ROOT))}


def main():
    records = [json.loads(x) for x in (ROOT / 'data/official/tasks.jsonl').read_text().splitlines()]
    # Only these fields cross into preparation. No gold data enters it.
    tasks = [{k: r[k] for k in ('instance_id', 'repo', 'base_commit', 'problem_statement')} for r in records]
    (ROOT / 'data/official/retrieval-tasks.jsonl').write_text(''.join(json.dumps(t) + '\n' for t in tasks))
    results, errors = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        jobs = {executor.submit(one, t): t for t in tasks}
        for i, job in enumerate(concurrent.futures.as_completed(jobs), 1):
            task = jobs[job]
            try:
                results.append(job.result()); print(i, len(tasks), task['instance_id'], 'ok', flush=True)
            except Exception as exc:
                errors.append({'instance_id': task['instance_id'], 'error': str(exc)}); print('ERROR', errors[-1], flush=True)
    (ROOT / 'data/official/preparation.json').write_text(json.dumps({'records': results, 'errors': errors}, indent=2))
    if errors:
        raise SystemExit('Official preparation incomplete')


if __name__ == '__main__':
    main()

"""Verify exact model inputs from public source, without calling a model."""
import hashlib
import json
import pathlib
from run_local_model import build_prompt
from graphaudit.chains import CorpusLoader
ROOT=pathlib.Path(__file__).resolve().parents[1]


def main():
    folder=ROOT/'results/E003R2-transport-recovery'
    source=folder/'responses.without-prompts.jsonl'
    if not source.exists():source=folder/'responses.jsonl'
    tasks={t['instance_id']:t for t in map(json.loads,(ROOT/'results/E001-import-graph/tasks.jsonl').read_text().splitlines())}
    rows=[json.loads(s) for s in source.read_text().splitlines()]
    cache={}
    for row in rows:
        task=tasks[row['instance_id']]
        if task['instance_id'] not in cache:
            cache[task['instance_id']]=CorpusLoader(ROOT/'data/corpora'/f"{task['instance_id']}.json.gz").files()
        prompt,paths=build_prompt(task,row['candidates'],cache[task['instance_id']])
        assert hashlib.sha256(prompt.encode()).hexdigest()==row['prompt_sha256'],(row['instance_id'],row['arm'])
        assert paths==row['candidates']
    print(f'{len(rows)} exact prompts reconstructed and hash-verified without inference or gold labels.')


if __name__=='__main__':main()

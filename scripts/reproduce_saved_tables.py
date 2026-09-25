"""Independently recompute saved means from per-task CSVs without gold access."""
import csv
import json
import pathlib
from collections import defaultdict
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def check_retrieval(run):
    folder=ROOT/'results'/run
    summary=json.loads((folder/'summary.json').read_text())
    rows=list(csv.DictReader((folder/'per_task.csv').open()))
    count=0
    for split, arms in summary['splits'].items():
        for arm, expected in arms.items():
            subset=[r for r in rows if r['split']==split and r['arm']==arm]
            assert len(subset)==expected['tasks']
            for field in ('hit1','hit5','hit10','recall10','all10','mrr10','candidate_coverage'):
                groups=defaultdict(list)
                for row in subset:groups[row['repo']].append(float(row[field]))
                macro=float(np.mean([np.mean(v) for v in groups.values()]))
                pooled=float(np.mean([float(r[field]) for r in subset]))
                assert abs(macro-expected['macro'][field])<1e-12,(run,split,arm,field)
                assert abs(pooled-expected['pooled'][field])<1e-12
                count+=2
    return count


def check_model(run):
    folder=ROOT/'results'/run
    summary=json.loads((folder/'summary.json').read_text())
    rows=list(csv.DictReader((folder/'per_task.csv').open()))
    count=0
    for arm, expected in summary['arms'].items():
        subset=[r for r in rows if r['arm']==arm];groups=defaultdict(list)
        for row in subset:groups[row['repo']].append(float(row['hit1']))
        assert abs(float(np.mean([np.mean(v) for v in groups.values()]))-expected['macro_hit1'])<1e-12
        assert abs(float(np.mean([float(r['hit1']) for r in subset]))-expected['pooled_hit1'])<1e-12
        count+=2
    return count


if __name__=='__main__':
    total=check_retrieval('E006-complete-corpus')+check_model('E003R2-transport-recovery')
    print(f'{total} saved table values independently reproduced from task rows.')
    print('Official aggregate results require the gated competition inputs for an independent rerun.')

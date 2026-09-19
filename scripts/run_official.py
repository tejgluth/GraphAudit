"""Official graph interventions; no reference patches are loaded here."""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from graphaudit.chains import CorpusLoader, GraphRetriever, graph_variants, langchain_versions
from graphaudit.core import Retriever, module_name, rewire

GRAPH_ARMS = ('rrf', 'diffusion', 'protected_3')


def graph_filename(task):
    return task['instance_id'].rsplit('_', 1)[0] + '_' + task['base_commit'] + '.json'


def collapsed_edges(graph, paths):
    modules = {module_name(p, set(paths)): i for i, p in enumerate(paths)}
    mapping = {}
    for node in graph['nodes']:
        key = node['id']
        value = key
        while value:
            if value in modules:
                mapping[key] = modules[value]; break
            value = value.rpartition('.')[0]
    edges = set()
    for edge in graph['edges']:
        if edge['source'] in mapping and edge['target'] in mapping:
            a, b = mapping[edge['source']], mapping[edge['target']]
            if a != b:
                edges.add(tuple(sorted((a, b))))
    return sorted(edges), {'provided_nodes': len(graph['nodes']), 'mapped_nodes': len(mapping), 'provided_edges': len(graph['edges']), 'collapsed_file_edges': len(edges), 'candidate_files': len(paths), 'mapped_source_files': len(set(mapping.values()))}


def one(task):
    source = ROOT / 'data/corpora' / f"{task['instance_id']}.json.gz"
    files = CorpusLoader(source, task['base_commit']).files()
    graphfile = ROOT / 'data/official/graphs' / graph_filename(task)
    graph = json.loads(graphfile.read_text())
    start = time.perf_counter(); r = Retriever(files)
    edges, mapping = collapsed_edges(graph, r.paths)
    query_start = time.perf_counter()
    query = task['problem_statement']
    arms = GraphRetriever(index=r, edges=edges).all_arms().invoke(query)
    query_seconds = time.perf_counter() - query_start
    diagnostics, edge_sets = {}, {'import': None, 'empty': []}
    for seed in (11, 29, 47):
        edge_sets[f'null_{seed}'], diagnostics[str(seed)] = rewire(edges, seed)
        edge_sets[f'import_null_{seed}'], _ = rewire(r.edges, seed)
    rng = random.Random(71)
    edge_sets['drop50'] = [e for e in edges if rng.random() >= .5]
    for variant, rankings in graph_variants(r, edge_sets).invoke(query).items():
        for arm in GRAPH_ARMS:
            arms[f'{variant}_{arm}'] = rankings[arm]
    return {'instance_id': task['instance_id'], 'repo': task['repo'], 'base_commit': task['base_commit'], 'split': 'official', 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'provided_graph_sha256': hashlib.sha256(graphfile.read_bytes()).hexdigest(), 'query_sha256': hashlib.sha256(task['problem_statement'].encode()).hexdigest(), 'candidate_files': r.paths, 'file_characters': {p: len(s) for p, s in files.items()}, 'diagnostics': r.diagnostics, 'mapping_diagnostics': mapping, 'null_diagnostics': diagnostics, 'rankings': arms, 'query_seconds': query_seconds, 'total_seconds': time.perf_counter() - start}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--run', required=True)
    args = parser.parse_args(); dest = ROOT / 'results' / args.run
    dest.mkdir(parents=True, exist_ok=False)
    data = ROOT / 'data/official/retrieval-tasks.jsonl'
    tasks = [json.loads(s) for s in data.read_text().splitlines()]
    manifest = {'tasks': len(tasks), 'task_file_sha256': hashlib.sha256(data.read_bytes()).hexdigest(), 'core_sha256': hashlib.sha256((ROOT / 'src/graphaudit/core.py').read_bytes()).hexdigest(), 'chains_sha256': hashlib.sha256((ROOT / 'src/graphaudit/chains.py').read_bytes()).hexdigest(), 'langchain': langchain_versions(), 'script_sha256': hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(), 'data_access': 'restricted competition input, raw results not for redistribution'}
    (dest / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    with (dest / 'rankings.jsonl').open('w') as out:
        with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
            jobs = {pool.submit(one, t): t for t in tasks}
            for j, future in enumerate(concurrent.futures.as_completed(jobs), 1):
                t = jobs[future]
                try:
                    row = future.result()
                except Exception as exc:
                    row = {'instance_id': t['instance_id'], 'repo': t['repo'], 'split': 'official', 'error': repr(exc)}
                out.write(json.dumps(row) + '\n'); out.flush()
                print(j, len(tasks), t['instance_id'], row.get('error', 'ok'), flush=True)
    (dest / 'COMPLETE').write_text('Rankings complete; gold not accessed.\n')


if __name__ == '__main__':
    main()

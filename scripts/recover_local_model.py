"""Replay transport failures only, preserving the original request and outputs."""
import argparse
import hashlib
import json
import pathlib
import time
import run_local_model
from graphaudit.chains import langchain_versions

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--source', required=True); parser.add_argument('--run', required=True)
    parser.add_argument('--base-url', default='http://127.0.0.1:11434')
    args = parser.parse_args(); source = ROOT / 'results' / args.source; dest = ROOT / 'results' / args.run
    run_local_model.BASE = args.base_url
    dest.mkdir(parents=True, exist_ok=False)
    original_manifest = json.loads((source / 'manifest.json').read_text())
    model = run_local_model.gemma()
    if original_manifest['model']['digest'] != model['digest']:
        raise RuntimeError(f"model digest changed since {args.source}: {original_manifest['model']['digest']} -> {model['digest']}")
    if original_manifest['ollama'] != run_local_model.request('/api/version'):
        raise RuntimeError(f'Ollama version differs from {args.source}; recovery requires the original runtime')
    manifest = {**original_manifest, 'recovery_langchain': langchain_versions(), 'transport_recovery_from': args.source, 'original_responses_sha256': hashlib.sha256((source / 'responses.jsonl').read_bytes()).hexdigest(), 'recovery_script_sha256': hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()}
    (dest / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    records = [json.loads(s) for s in (source / 'responses.jsonl').read_text().splitlines()]
    with (dest / 'responses.jsonl').open('w') as out:
        for i, original in enumerate(records, 1):
            row = dict(original)
            if 'response' not in row:
                assert 'error' in row
                assert hashlib.sha256(row['prompt'].encode()).hexdigest() == row['prompt_sha256']
                row['transport_attempts'] = [{'error': row.pop('error'), 'run': args.source}]
                for attempt in range(3):
                    try:
                        row['response'] = run_local_model.choose(row['prompt'], row['candidates'], original_manifest['options'])
                        row['transport_attempts'].append({'attempt': attempt + 1, 'status': 'completed'})
                        break
                    except Exception as exc:
                        row['transport_attempts'].append({'attempt': attempt + 1, 'error': str(exc)})
                        if attempt == 2:
                            row['error'] = str(exc)
                        else:
                            time.sleep(2)
            else:
                row['preserved_from_run'] = args.source
            out.write(json.dumps(row, ensure_ascii=False) + '\n'); out.flush()
            print(i, len(records), row['instance_id'], row['arm'], 'preserved' if 'preserved_from_run' in row else row.get('error', 'recovered'), flush=True)
    (dest / 'COMPLETE').write_text('Transport recovery completed; original predictions preserved.\n')


if __name__ == '__main__':
    main()

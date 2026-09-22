"""Package original code and unrestricted evidence, excluding competition data."""
import base64
import hashlib
import io
import json
import pathlib
import zipfile

ROOT=pathlib.Path(__file__).resolve().parents[1]


def main():
    files={}
    for rel in ('README.md','LICENSE','requirements.txt','data/pilot-ids.json','data/manifest.json'):
        files[rel]=(ROOT/rel).read_bytes()
    for folder,pattern in (('src','*.py'),('scripts','*.py'),('tests','*.py')):
        for p in (ROOT/folder).rglob(pattern):
            if 'sources' in p.relative_to(ROOT).parts:
                continue
            files[str(p.relative_to(ROOT))]=p.read_bytes()
    # Include public external-data metrics and model metrics, not source corpora,
    # raw third-party code excerpts or restricted competition-derived task rows.
    for run in ('E006-complete-corpus','E003R2-transport-recovery'):
        for filename in ('summary.json','per_task.csv','manifest.json'):
            p=ROOT/'results'/run/filename
            files[str(p.relative_to(ROOT))]=p.read_bytes()
    p=ROOT/'results/E006-complete-corpus/graph-analysis.json'
    files[str(p.relative_to(ROOT))]=p.read_bytes()
    # The original model cohort is public SWE-bench data, needed by the exact
    # rerun script. The dataset's original provenance and license are retained.
    p=ROOT/'results/E001-import-graph/tasks.jsonl';files[str(p.relative_to(ROOT))]=p.read_bytes()
    for filename in ('summary.json','per_task.csv'):
        p=ROOT/'results/E001-import-graph'/filename;files[str(p.relative_to(ROOT))]=p.read_bytes()
    p=ROOT/'results/E001-import-graph/rankings.jsonl';files[str(p.relative_to(ROOT))]=p.read_bytes()
    p=ROOT/'results/E001-import-graph/frozen-source/core.py';files[str(p.relative_to(ROOT))]=p.read_bytes()
    response_rows=[json.loads(s) for s in (ROOT/'results/E003R2-transport-recovery/responses.jsonl').read_text().splitlines()]
    public_rows=[{k:v for k,v in r.items() if k!='prompt'} for r in response_rows]
    files['results/E003R2-transport-recovery/responses.without-prompts.jsonl']=''.join(json.dumps(r)+'\n' for r in public_rows).encode()
    for p in (ROOT/'paper/figures').glob('*'):
        if p.suffix in ('.png','.pdf'):files[str(p.relative_to(ROOT))]=p.read_bytes()
    for rel in ('output/pdf/graphaudit-paper-latex.pdf','paper/graphaudit.tex','paper/refs.bib'):
        files[rel]=(ROOT/rel).read_bytes()
    # Aggregate official evidence only; no instance labels or raw rankings.
    off=json.loads((ROOT/'results/E007-official-complete/summary.json').read_text())
    aggregate={'selected':off['selected'],'errors':len(off['errors']),'excluded':len(off['excluded']),'splits':off['splits']}
    files['paper/official-aggregate.json']=json.dumps(aggregate,indent=2).encode()
    offgraph=json.loads((ROOT/'results/E007-official-complete/graph-analysis.json').read_text())
    files['paper/official-graph-aggregate.json']=json.dumps(offgraph,indent=2).encode()
    # Credential guard compares actual configured values in memory; never prints them.
    config=pathlib.Path.home()/'.kaggle/kaggle.json'
    credentials=json.loads(config.read_text()) if config.exists() else {}
    secret=credentials.get('key','').encode()
    for name,content in files.items():
        if secret and secret in content:raise ValueError(f'Credential detected in {name}')
        if name.startswith(('data/official','results/E005','results/E007')):
            raise ValueError(f'Restricted competition file would be published: {name}')
    hashes={name:hashlib.sha256(data).hexdigest() for name,data in sorted(files.items())}
    files['ARTIFACT-MANIFEST.json']=json.dumps(hashes,indent=2).encode()
    buffer=io.BytesIO()
    # LZMA keeps the self-contained notebook below Kaggle's 1 MB source limit.
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_LZMA) as z:
        for name,data in sorted(files.items()):
            info=zipfile.ZipInfo(name,date_time=(2026,10,22,0,0,0));info.compress_type=zipfile.ZIP_LZMA
            z.writestr(info,data)
    blob=buffer.getvalue();dest=ROOT/'dist';dest.mkdir(exist_ok=True)
    (dest/'graphaudit-research.zip').write_bytes(blob)
    encoded=base64.b64encode(blob).decode()
    def md(s):return {'cell_type':'markdown','metadata':{},'source':s.splitlines(True)}
    def code(s):return {'cell_type':'code','metadata':{},'source':s.splitlines(True),'outputs':[],'execution_count':None}
    install=code("import subprocess, sys\nsubprocess.run([sys.executable,'-m','pip','install','-q','langchain-core>=1.9','langchain-ollama>=1.2'],check=True)\n")
    cells=[md('''# GraphAudit: Does the code graph help, or just change the context?

Companion resource for the **Google Gemma 4 Developer Agent Paper Track**.

This notebook verifies the original-code artifact, runs its invariant tests, and independently reconstructs saved external-data tables. It contains aggregate official results only; restricted competition task records and derived labels are excluded. Full public-source reruns are optional and run in `/tmp`, keeping fetched source and reference patches out of published notebook output files.

The paper reports localization, not test-passing software repair. Graph retrieval is not universally beneficial. Read the README before interpreting the results.
'''),install,code('''import base64, hashlib, io, json, pathlib, zipfile, subprocess, sys, shutil
PROJECT=pathlib.Path('/tmp/graphaudit-reproduction')
PROJECT.mkdir(parents=True,exist_ok=True)
PAYLOAD='''+repr(encoded)+'''
with zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))) as archive:
    for name in archive.namelist():
        target=(PROJECT/name).resolve()
        assert target.is_relative_to(PROJECT.resolve())
    archive.extractall(PROJECT)
manifest=json.loads((PROJECT/'ARTIFACT-MANIFEST.json').read_text())
for name,digest in manifest.items():
    assert hashlib.sha256((PROJECT/name).read_bytes()).hexdigest()==digest,name
print('Verified',len(manifest),'artifact files.')
'''),md('## Verify invariants and reproduce external tables'),code('''subprocess.run([sys.executable,'-m','pytest','-q',str(PROJECT/'tests')],check=True)
subprocess.run([sys.executable,str(PROJECT/'scripts/reproduce_saved_tables.py')],check=True)
'''),md('## Read the measured findings'),code('''from IPython.display import display, Image
display(Image(filename=str(PROJECT/'paper/figures/retrieval.png')))
display(Image(filename=str(PROJECT/'paper/figures/intervention-model.png')))
official=json.loads((PROJECT/'paper/official-aggregate.json').read_text())
print('Official task count:',official['selected'])
'''),md('## Optional: full public-data retrieval rerun\nEnable internet and set `RUN_FULL=True`. This fetches exact public repository commits and the pinned SWE-bench Lite data. It requires CPU time and network access, but no GPU, model API key, or execution of fetched repository code.'),code('''RUN_FULL=False
if RUN_FULL:
    subprocess.run([sys.executable,str(PROJECT/'scripts/prepare_public.py'),'--per-repo','999','--workers','4'],check=True)
    run='independent-full-rerun'
    subprocess.run([sys.executable,str(PROJECT/'scripts/run_retrieval.py'),'--run',run,'--workers','2'],check=True)
    subprocess.run([sys.executable,str(PROJECT/'scripts/score.py'),'--run',run],check=True)
    subprocess.run([sys.executable,str(PROJECT/'scripts/analyze_graphs.py'),'--run',run],check=True)
'''),md('## Official-data rerun and local Gemma study\nThe original scripts are in the downloadable source artifact. Official analysis requires joining the main competition and supplying its gated `tasks.jsonl` and `graphs/` in a private working directory. Do not publish those files, labels, or raw official rankings as notebook outputs. Use `prepare_official.py`, `run_official.py`, then `score.py --gold-source data/official/tasks.jsonl`.\n\nThe Gemma study uses a pinned local Ollama 0.40.8 runtime, the full recorded model digest, exact prompts and fixed decoding. Its model is not the official QAT checkpoint. `run_local_model.py` records actual inference; `recover_local_model.py` only replays transport failures while enforcing the original runtime and model identity.'),code('''OUTPUT=pathlib.Path('/kaggle/working') if pathlib.Path('/kaggle/working').exists() else pathlib.Path.cwd()
shutil.copyfile(PROJECT/'output/pdf/graphaudit-paper-latex.pdf',OUTPUT/'graphaudit-paper.pdf')
with zipfile.ZipFile(OUTPUT/'graphaudit-research.zip','w',zipfile.ZIP_DEFLATED) as archive:
    for name in manifest:
        archive.write(PROJECT/name,name)
    archive.write(PROJECT/'ARTIFACT-MANIFEST.json','ARTIFACT-MANIFEST.json')
print('Published outputs contain original code, public external metrics, aggregate official evidence, and the paper. No fetched repository corpora or restricted competition records are included.')
''')]
    notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.11'}},'nbformat':4,'nbformat_minor':5}
    folder=ROOT/'notebooks/kaggle';folder.mkdir(parents=True,exist_ok=True)
    (folder/'graphaudit.ipynb').write_text(json.dumps(notebook))
    metadata={'id':'tejasgluth/graphaudit-code-graph-intervention-benchmark','title':'GraphAudit - Code Graph Intervention Benchmark','code_file':'graphaudit.ipynb','language':'python','kernel_type':'notebook','is_private':False,'enable_gpu':False,'enable_internet':True,'dataset_sources':[],'competition_sources':['gemma-4-developer-agent'],'kernel_sources':[],'model_sources':[]}
    (folder/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2))
    print('Artifact files:',len(files),'zip bytes:',len(blob),'notebook bytes:',(folder/'graphaudit.ipynb').stat().st_size)


if __name__=='__main__':main()

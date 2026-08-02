# GraphAudit

A research project for the Google Gemma 4 Developer Agent **Paper Track**. It tests whether static dependency edges improve issue localization after controlling the source corpus, lexical seeds, and retrieval slots.

**Completed study:** 300 external tasks, 129 official public tasks, and 162 local Gemma arm requests on 54 tasks. All final tasks were scored with no exclusions or execution errors. The 1,887-word paper and public reproduction artifact report both gains and harms. Paper judging is private; no leaderboard rank or patch-resolution result is claimed. See [paper](output/pdf/graphaudit-paper.pdf) and [source manifest](data/source-manifest.json).

## Reproduce

Python 3.11+; CPU retrieval runs require a few GB of RAM and internet to fetch exact-commit public source archives. Repository code is parsed, never executed.

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest -q
.venv/bin/python scripts/prepare_public.py --per-repo 999 --workers 4
.venv/bin/python scripts/run_retrieval.py --run my-confirmation --split confirmation --workers 2
.venv/bin/python scripts/score.py --run my-confirmation
.venv/bin/python scripts/analyze_graphs.py --run my-confirmation
```

`data/pilot-ids.json` preserves the initial 78-task cohort; the remaining 222 are the frozen confirmation cohort. Existing run directories are never overwritten. Each run records task, code, query, source and data hashes. Reference patches remain in `data/raw/gold.jsonl` and are read only by scoring scripts.

The retriever compares file/chunk BM25, lexical-seeded import-graph diffusion, reciprocal-rank fusion, and prefix-protected fusion. Its graph null uses degree-preserving double-edge swaps, not additional training examples. Tests verify degrees, deterministic controls, lexical-prefix inclusion, probability conservation, source filtering, and import resolution.

## Paper

The paper source is [paper/graphaudit.tex](paper/graphaudit.tex), with references in `paper/refs.bib`. Rebuilding needs a TeX distribution with `pdflatex` and `bibtex` (BasicTeX is enough):

```sh
.venv/bin/python scripts/build_paper.py
```

This redraws the figures from the saved results, writes `paper/evidence.json`, and compiles `output/pdf/graphaudit-paper-latex.pdf`. Numbers in the `.tex` are written by hand, so update them if results change. `output/pdf/graphaudit-paper.pdf` is the version that was submitted.

## LangChain

The project runs on `langchain-core` and `langchain-ollama`. [chains.py](src/graphaudit/chains.py) holds the integration: `CorpusLoader` (document loader), `GraphRetriever` (retriever for any ranking arm), `graph_variants` (one query over several graphs in parallel) and `file_choice_chain` (Gemma through `ChatOllama`). The ranking algorithms stay in `core.py`, and scoring does not use LangChain.

```python
from graphaudit.chains import CorpusLoader, GraphRetriever

documents = CorpusLoader("data/corpora/<instance_id>.json.gz").load()
retriever = GraphRetriever.from_documents(documents, arm="protected_3")
retriever.invoke("issue text")
```

Importing `chains.py` turns LangSmith tracing off, so issue text and gated competition inputs are not uploaded. The published results were produced before LangChain was added.

## Real local model experiment

Requires an already-installed Ollama Gemma 4 model named `gemma4:latest`. Uses its actual digest, saves prompts and raw responses, and chooses one file from a source candidate set.

```sh
.venv/bin/python scripts/run_local_model.py --run my-model
.venv/bin/python scripts/score_local_model.py --run my-model
```

This command uses the original E001 cohort and candidate rankings archived in this project. Download its public source using `prepare_public.py` first. It is a **localization** experiment, not autonomous repair. Source excerpts have equal character caps; actual token counts are recorded and need not be equal. Public response records omit copied source excerpts, retain prompt hashes and raw predictions, and can be checked with `verify_prompt_reconstruction.py`. Do not treat shared responses as independent observations.

## Provenance and scope

- External issues: [SWE-bench Lite](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite), pinned dataset revision in `data/manifest.json`.
- Source: exact public repository base commits, with individual source hashes and archive hashes in `data/source-manifest.json`.
- Original code: Apache-2.0. External issue text and repository source retain their original licenses; source corpora are downloaded separately and are not included in the code release.
- Prior work is cited in the paper, including RepoGraph, Agentless, CodeGraph-Loc, and the competition localization notebook. Graph retrieval, PPR and rank fusion are existing techniques. The contribution under study is the paired intervention/evidence protocol and harm accounting.
- No restricted competition data is redistributed. Kaggle credentials are never stored in this project.

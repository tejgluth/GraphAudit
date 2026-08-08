"""LangChain interface to the corpus, the graph retriever and the local model."""
from __future__ import annotations

import gzip
import json
import os
from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path
from typing import Any

# LangSmith tracing would upload issue text and source, including the gated
# competition inputs, if the user's shell happens to enable it.
for _flag in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"):
    os.environ[_flag] = "false"

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableLambda, RunnableParallel
from langchain_ollama import ChatOllama

from graphaudit.core import Retriever

SELECT_FILE = PromptTemplate.from_template(
    "Select the ONE production Python file most likely to require a change to resolve this issue. "
    "Use the supplied source excerpts and issue evidence. Excerpts may be incomplete. "
    "Return JSON with the file path.\n\nISSUE:\n{issue}\n\nCANDIDATE SOURCE EXCERPTS:\n{excerpts}"
)


def langchain_versions() -> dict[str, str]:
    return {name: version(name) for name in ("langchain-core", "langchain-ollama")}


class CorpusLoader(BaseLoader):
    """One Document per source file in a prepared corpus archive."""

    def __init__(self, path: Path, base_commit: str | None = None):
        self.path = Path(path)
        self.base_commit = base_commit

    def lazy_load(self) -> Iterator[Document]:
        corpus = json.loads(gzip.decompress(self.path.read_bytes()))
        if self.base_commit is not None and corpus["base_commit"] != self.base_commit:
            raise ValueError(f"corpus {self.path.name} is at {corpus['base_commit']}, expected {self.base_commit}")
        for path, source in corpus["files"].items():
            yield Document(page_content=source, metadata={"source": path, "repo": corpus["repo"], "base_commit": corpus["base_commit"]})

    def files(self) -> dict[str, str]:
        return {doc.metadata["source"]: doc.page_content for doc in self.lazy_load()}


class GraphRetriever(BaseRetriever):
    """Rank files with one arm; edges=None uses the index's own import graph."""

    index: Any
    edges: Any = None
    arm: str = "rrf"

    @classmethod
    def from_documents(cls, documents: list[Document], **kwargs) -> GraphRetriever:
        return cls(index=Retriever({d.metadata["source"]: d.page_content for d in documents}), **kwargs)

    def _get_relevant_documents(self, query: str, *, run_manager) -> list[Document]:
        ranking = self.index.ranked(query, self.edges)[self.arm]
        return [Document(page_content=self.index.files[p], metadata={"source": p, "rank": i, "arm": self.arm}) for i, p in enumerate(ranking, 1)]

    def all_arms(self) -> Runnable[str, dict[str, list[str]]]:
        return RunnableLambda(lambda query: self.index.ranked(query, self.edges))


def graph_variants(index: Retriever, edge_sets: dict[str, list[tuple[int, int]] | None]) -> Runnable[str, dict]:
    """Rank one query under several graphs, keyed by variant name."""
    return RunnableParallel({name: GraphRetriever(index=index, edges=edges).all_arms() for name, edges in edge_sets.items()})


def _ollama_record(message) -> dict:
    # Same shape as a raw /api/chat response, which the archived runs and scorer use.
    meta = {k: v for k, v in message.response_metadata.items() if k not in ("model_name", "model_provider", "logprobs", "message")}
    return {**meta, "message": {"role": "assistant", "content": message.content}}


def file_choice_chain(model: str, base_url: str, paths: list[str], options: dict) -> Runnable[str, dict]:
    schema = {"type": "object", "properties": {"file": {"type": "string", "enum": paths}}, "required": ["file"], "additionalProperties": False}
    llm = ChatOllama(model=model, base_url=base_url, reasoning=False, format=schema, keep_alive="30m", client_kwargs={"timeout": 300}, **options)
    return llm | RunnableLambda(_ollama_record)

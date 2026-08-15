import gzip
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest

from graphaudit.chains import CorpusLoader, GraphRetriever, file_choice_chain, graph_variants
from graphaudit.core import Retriever, rewire

FILES = {"pkg/cache.py": "def evict():\n    return 'cache expiry'\n", "pkg/view.py": "from .cache import evict\n", "pkg/other.py": "x = {'a': 1}\n"}


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "task.json.gz"
    path.write_bytes(gzip.compress(json.dumps({"repo": "o/r", "base_commit": "abc", "files": FILES}).encode()))
    return path


def test_loader_round_trips_source_and_checks_commit(archive):
    assert CorpusLoader(archive, "abc").files() == FILES
    with pytest.raises(ValueError, match="expected def"):
        CorpusLoader(archive, "def").load()


def test_retriever_returns_documents_in_core_ranking_order(archive):
    documents = CorpusLoader(archive).load()
    for arm in ("chunk_bm25", "rrf", "protected_3"):
        found = GraphRetriever.from_documents(documents, arm=arm).invoke("cache expiry")
        assert [d.metadata["source"] for d in found] == Retriever(FILES).ranked("cache expiry")[arm]
        assert all(d.page_content == FILES[d.metadata["source"]] for d in found)


def test_graph_variants_match_direct_calls_and_keep_empty_distinct_from_default():
    # Only z.py matches the query; b.py can outrank a.py only through its import edge.
    index = Retriever({"a.py": "x = 1\n", "b.py": "import z\n", "z.py": "expiry = 1\n"})
    sets = {"import": None, "empty": [], "null": rewire(index.edges, 11)[0]}
    got = graph_variants(index, sets).invoke("expiry")
    assert got == {name: index.ranked("expiry", edges) for name, edges in sets.items()}
    assert got["import"]["diffusion"] == ["z.py", "b.py", "a.py"]
    assert got["empty"]["diffusion"] == ["z.py", "a.py", "b.py"]


def test_model_chain_sends_frozen_decoding_settings_and_keeps_raw_response_shape():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"model": "m", "created_at": "2026-01-01T00:00:00Z", "message": {"role": "assistant", "content": '{"file": "a.py"}'}, "done": True, "done_reason": "stop", "prompt_eval_count": 7, "eval_count": 3}).encode() + b"\n"
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    options = {"temperature": 0, "seed": 42, "num_ctx": 16384, "num_predict": 128}
    try:
        reply = file_choice_chain("m", f"http://127.0.0.1:{server.server_port}", ["a.py"], options).invoke("pick {one}")
    finally:
        server.shutdown()
        server.server_close()
    sent = seen[0]
    assert sent["options"] == options and sent["think"] is False and sent["keep_alive"] == "30m"
    assert sent["format"]["properties"]["file"]["enum"] == ["a.py"]
    assert [(m["role"], m["content"]) for m in sent["messages"]] == [("user", "pick {one}")]
    assert json.loads(reply["message"]["content"]) == {"file": "a.py"}
    assert reply["prompt_eval_count"] == 7 and reply["eval_count"] == 3


def test_tracing_is_disabled():
    assert os.environ["LANGSMITH_TRACING"] == os.environ["LANGCHAIN_TRACING_V2"] == "false"

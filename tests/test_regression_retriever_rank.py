from langchain_core.documents import Document

from graphaudit.chains import GraphRetriever


def test_retriever_rank_metadata_is_one_based():
    documents = [Document(page_content="def cache():\n    return 1\n", metadata={"source": "pkg/cache.py"})]
    found = GraphRetriever.from_documents(documents).invoke("cache")
    assert found[0].metadata["rank"] == 1

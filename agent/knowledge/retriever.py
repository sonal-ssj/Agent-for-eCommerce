from typing import Protocol

from agent.knowledge.bm25 import BM25Retriever
from agent.knowledge.hybrid import HybridRetriever
from agent.knowledge.models import RetrievalResult
from agent.knowledge.vector import VectorRetriever


class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, k: int = 3) -> RetrievalResult: ...


BACKENDS = {
    "bm25": BM25Retriever,
    "vector": VectorRetriever,
    "hybrid": HybridRetriever,
}


def build_retriever(name: str, corpus_dir: str) -> Retriever:
    if name not in BACKENDS:
        raise ValueError(f"unknown retriever {name!r}; choose from {sorted(BACKENDS)}")
    return BACKENDS[name](corpus_dir)

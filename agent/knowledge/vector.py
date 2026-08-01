import uuid

import chromadb
from chromadb.utils import embedding_functions

from agent.knowledge.bm25 import load_corpus
from agent.knowledge.models import Chunk, RetrievalResult

MODEL = "all-MiniLM-L6-v2"

# Cosine similarity is well behaved for ranking and poorly calibrated as an
# absolute measure, so these differ from the BM25 values. Calibrated in Task 6.
TAU_LOW = 0.25
TAU_HIGH = 0.45


class VectorRetriever:
    name = "vector"

    def __init__(self, corpus_dir: str) -> None:
        docs = load_corpus(corpus_dir)
        client = chromadb.EphemeralClient()
        # EphemeralClient() shares backend state across instances within a
        # process, so a fixed collection name collides the moment a second
        # VectorRetriever is constructed (e.g. HybridRetriever in Task 5).
        # A unique name per instance keeps each retriever's embeddings
        # isolated without risking a get_or_create_collection silently
        # reusing another instance's (possibly different) corpus.
        self._collection = client.create_collection(
            name=f"policy-{uuid.uuid4().hex}",
            metadata={"hnsw:space": "cosine"},
            embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=MODEL
            ),
        )
        self._collection.add(
            ids=[doc_id for doc_id, _ in docs],
            documents=[body for _, body in docs],
        )

    def retrieve(self, query: str, k: int = 3) -> RetrievalResult:
        raw = self._collection.query(query_texts=[query], n_results=k)
        chunks = [
            # Chroma returns cosine distance; similarity is 1 - distance.
            Chunk(doc_id=doc_id, text=text, score=1.0 - distance, retriever=self.name)
            for doc_id, text, distance in zip(
                raw["ids"][0], raw["documents"][0], raw["distances"][0]
            )
        ]
        top = chunks[0].score if chunks else 0.0
        return RetrievalResult(
            chunks=chunks,
            abstained=top < TAU_LOW,
            needs_llm_check=TAU_LOW <= top < TAU_HIGH,
        )

import uuid

import chromadb
from chromadb.utils import embedding_functions

from agent.knowledge.bm25 import load_corpus
from agent.knowledge.models import Chunk, RetrievalResult

MODEL = "all-MiniLM-L6-v2"

# Cosine similarity is well behaved for ranking and poorly calibrated as an
# absolute measure, so this differs from the BM25 value. Calibrated in Task 6
# against GARBAGE (non-question strings), not against uncovered-but-sensible
# questions. This is a conservative garbage floor only -- it catches "nothing
# retrieved at all", not relevance. Sensible uncovered questions (easy
# negatives) and hard negatives that share vocabulary with a document (e.g.
# "restocking fee for an international return" against return-window.md) are
# EXPECTED to pass this floor; the LLM relevance check downstream is what
# catches those, since a score cannot tell "shares vocabulary with this
# document" from "is answered by this document".
#
# Measured garbage top-1 scores: 0.0442, 0.1081, 0.0623, 0.0453 -- highest
# 0.1081, comfortably below the lowest covered score (0.4975, "the item
# arrived broken, what do I do?"). Floor set at 25% of the way from the
# garbage ceiling to the lowest covered score, biased low per "a false abstain
# is unrecoverable, a false pass costs one cheap call":
# 0.1081 + (0.4975 - 0.1081) * 0.25 = 0.2054 -> 0.21.
TAU_FLOOR = 0.21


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
        abstained = top < TAU_FLOOR
        return RetrievalResult(
            chunks=chunks,
            abstained=abstained,
            # No grey band. Everything above the floor gets an LLM relevance
            # check, because a score cannot tell "shares vocabulary with this
            # document" from "is answered by this document".
            needs_llm_check=not abstained,
        )

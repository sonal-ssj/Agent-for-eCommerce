import numpy as np
from sentence_transformers import SentenceTransformer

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
        self._doc_ids = [doc_id for doc_id, _ in docs]
        self._texts = [body for _, body in docs]
        self._model = SentenceTransformer(MODEL)
        # normalize_embeddings=True makes a plain dot product equal cosine
        # similarity, so scoring below needs nothing fancier than a
        # matrix-vector multiply -- no HNSW index, no external service, no
        # per-instance collection to keep isolated (each VectorRetriever just
        # holds its own numpy array).
        self._embeddings = self._model.encode(
            self._texts, normalize_embeddings=True, convert_to_numpy=True
        )

    def retrieve(self, query: str, k: int = 3) -> RetrievalResult:
        query_embedding = self._model.encode(
            query, normalize_embeddings=True, convert_to_numpy=True
        )
        scores = self._embeddings @ query_embedding
        order = np.argsort(scores)[::-1][:k]
        chunks = [
            Chunk(doc_id=self._doc_ids[i], text=self._texts[i],
                  score=float(scores[i]), retriever=self.name)
            for i in order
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

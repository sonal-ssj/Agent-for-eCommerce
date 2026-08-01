from agent.knowledge.bm25 import BM25Retriever
from agent.knowledge.models import Chunk, RetrievalResult
from agent.knowledge.vector import VectorRetriever

RRF_K = 60


class HybridRetriever:
    """Abstention is decided BEFORE fusion, on raw per-backend scores.

    Reciprocal-rank fusion scores a document by its rank, not its relevance: a
    document ranked first in both lists always scores 1/61 + 1/61, whether it
    answers the question perfectly or is entirely off topic. No threshold can
    work on that. So each backend decides "is anything here relevant?" using
    its own calibrated threshold, and RRF is left to do only what it is good
    at — ordering what already survived.
    """

    name = "hybrid"

    def __init__(self, corpus_dir: str) -> None:
        self._bm25 = BM25Retriever(corpus_dir)
        self._vector = VectorRetriever(corpus_dir)

    def retrieve(self, query: str, k: int = 3) -> RetrievalResult:
        lexical = self._bm25.retrieve(query, k=k)
        semantic = self._vector.retrieve(query, k=k)

        if lexical.abstained and semantic.abstained:
            return RetrievalResult(chunks=[], abstained=True, needs_llm_check=False)

        # An abstaining backend's chunks are noise, not signal, and neither
        # backend empties its chunk list when it abstains (abstained is a
        # flag, not an emptied result). If we fused them in anyway, an
        # off-topic rank-1 doc from the abstaining backend would tie the
        # confident backend's rank-1 doc on RRF score and, via stable sort,
        # could land ahead of it. So only backends that didn't abstain get a
        # vote in fusion.
        contributing = [result for result in (lexical, semantic) if not result.abstained]

        ranks: dict[str, float] = {}
        texts: dict[str, str] = {}
        for result in contributing:
            for rank, chunk in enumerate(result.chunks, start=1):
                ranks[chunk.doc_id] = ranks.get(chunk.doc_id, 0.0) + 1.0 / (RRF_K + rank)
                texts[chunk.doc_id] = chunk.text

        fused = sorted(
            (Chunk(doc_id=doc_id, text=texts[doc_id], score=score, retriever=self.name)
             for doc_id, score in ranks.items()),
            key=lambda c: c.score,
            reverse=True,
        )[:k]

        return RetrievalResult(
            chunks=fused,
            abstained=False,
            # The fused score cannot answer this, so defer to the backends
            # that actually contributed to this result. Since Task 6, each
            # backend's needs_llm_check is just `not abstained`, so every
            # contributing result here has needs_llm_check=True by
            # construction (a backend that didn't abstain always needs the
            # check) -- this `any(...)` is currently a tautology, not live
            # branching logic. Kept as `any(...)` rather than hardcoded True
            # so this still does the right thing if a backend's flag
            # derivation ever changes independently again.
            needs_llm_check=any(result.needs_llm_check for result in contributing),
        )

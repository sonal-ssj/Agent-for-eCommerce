import math
import re
from collections import Counter
from pathlib import Path

from agent.knowledge.models import Chunk, RetrievalResult

K1 = 1.5
B = 0.75

# Calibrated in Task 6. This is a conservative garbage floor only -- it
# catches the "nothing retrieved at all" case (score ~= 0), not relevance.
# Hard negatives that share vocabulary with a document (e.g. "restocking fee
# for an international return" against return-window.md, which mentions
# "restocking", "fee", "return") score well above this floor and are expected
# to pass it; the LLM relevance check downstream is what catches those, since
# a score cannot tell "shares vocabulary with this document" from "is
# answered by this document". Set well below the lowest covered score (1.3865)
# and above the easy negatives (0.0000).
TAU_FLOOR = 0.35


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def load_corpus(corpus_dir: str) -> list[tuple[str, str]]:
    """Returns (doc_id, body) pairs. Frontmatter is stripped from the body but
    doc_id is taken from the filename, so the two can never disagree."""
    docs = []
    for path in sorted(Path(corpus_dir).glob("*.md")):
        text = path.read_text()
        body = text.split("---", 2)[-1].strip() if text.startswith("---") else text
        docs.append((path.stem, body))
    return docs


class BM25Retriever:
    name = "bm25"

    def __init__(self, corpus_dir: str) -> None:
        self._docs = load_corpus(corpus_dir)
        self._tokens = [tokenize(body) for _, body in self._docs]
        self._lengths = [len(t) for t in self._tokens]
        self._avgdl = sum(self._lengths) / len(self._lengths)
        self._freqs = [Counter(t) for t in self._tokens]
        n_docs = len(self._docs)
        df = Counter(term for tokens in self._tokens for term in set(tokens))
        self._idf = {
            term: math.log(1 + (n_docs - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def doc_ids(self) -> list[str]:
        return [doc_id for doc_id, _ in self._docs]

    def _score(self, query_terms: list[str], index: int) -> float:
        freq, length = self._freqs[index], self._lengths[index]
        total = 0.0
        for term in query_terms:
            if term not in self._idf:
                continue
            f = freq[term]
            if f == 0:
                continue
            denom = f + K1 * (1 - B + B * length / self._avgdl)
            total += self._idf[term] * f * (K1 + 1) / denom
        return total

    def retrieve(self, query: str, k: int = 3) -> RetrievalResult:
        terms = tokenize(query)
        scored = sorted(
            (
                Chunk(doc_id=self._docs[i][0], text=self._docs[i][1],
                      score=self._score(terms, i), retriever=self.name)
                for i in range(len(self._docs))
            ),
            key=lambda c: c.score,
            reverse=True,
        )[:k]
        top = scored[0].score if scored else 0.0
        abstained = top < TAU_FLOOR
        return RetrievalResult(
            chunks=scored,
            abstained=abstained,
            # No grey band. Everything above the floor gets an LLM relevance
            # check, because a score cannot tell "shares vocabulary with this
            # document" from "is answered by this document".
            needs_llm_check=not abstained,
        )

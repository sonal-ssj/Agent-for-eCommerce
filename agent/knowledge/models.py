from dataclasses import dataclass, field


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    text: str
    score: float
    retriever: str


@dataclass(frozen=True)
class RetrievalResult:
    """`abstained` means nothing in the corpus covers this. `needs_llm_check`
    means the score sits in the grey band and a model should confirm relevance
    before the chunks are used (system-design.md §7.3)."""

    chunks: list[Chunk] = field(default_factory=list)
    abstained: bool = False
    needs_llm_check: bool = False

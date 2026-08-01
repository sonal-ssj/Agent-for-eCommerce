from dataclasses import dataclass, field


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    text: str
    score: float
    retriever: str


@dataclass(frozen=True)
class RetrievalResult:
    """`abstained` means the top score didn't even clear the conservative
    garbage floor (nothing meaningful was retrieved at all). `needs_llm_check`
    is `not abstained` -- there is no grey band any more, because a raw score
    cannot tell "shares vocabulary with this document" from "is answered by
    this document"; everything that survives the floor gets an LLM relevance
    check before the chunks are used (Task 6; system-design.md §7.3)."""

    chunks: list[Chunk] = field(default_factory=list)
    abstained: bool = False
    needs_llm_check: bool = False

import pytest

from agent.knowledge.hybrid import HybridRetriever
from agent.knowledge.models import Chunk, RetrievalResult
from agent.knowledge.retriever import build_retriever

CORPUS = "agent/knowledge/corpus"


@pytest.fixture(scope="module")
def retriever():
    return HybridRetriever(CORPUS)


def test_name(retriever):
    assert retriever.name == "hybrid"


def test_refund_question_retrieves_refund_doc(retriever):
    assert retriever.retrieve("how long do I have to get a refund?").chunks[0].doc_id == "refund-eligibility"


def test_abstains_on_the_uncovered_question(retriever):
    """The whole point of pre-fusion abstention. RRF scores encode rank, not
    relevance, so this could never be decided on the fused output."""
    assert retriever.retrieve("who pays international customs and import duties?").abstained


def test_does_not_abstain_on_a_covered_question(retriever):
    assert not retriever.retrieve("how long do I have to get a refund?").abstained


def test_abstained_result_carries_no_chunks(retriever):
    result = retriever.retrieve("who pays international customs and import duties?")
    assert result.chunks == []


def test_build_retriever_returns_each_backend():
    for name in ("bm25", "vector", "hybrid"):
        assert build_retriever(name, CORPUS).name == name


def test_build_retriever_rejects_unknown_name():
    with pytest.raises(ValueError, match="unknown retriever"):
        build_retriever("magic", CORPUS)


@pytest.mark.parametrize("name", ["bm25", "vector", "hybrid"])
def test_all_backends_abstain_on_the_uncovered_question(name):
    """Uniform behaviour is the contract. Hybrid must not be quietly weaker
    than the two retrievers it combines."""
    retriever = build_retriever(name, CORPUS)
    assert retriever.retrieve("who pays international customs and import duties?").abstained


# --- Unit tests against stub backends -----------------------------------
#
# The tests above exercise HybridRetriever against the real corpus, which is
# the right integration check but cannot pin the fusion logic itself: on the
# real corpus, either both backends abstain or neither does, so nothing here
# exercises the "exactly one backend abstains" path, and nothing inspects RRF
# ordering or needs_llm_check directly. These tests inject stub backends with
# controlled RetrievalResults to pin that logic precisely.


class StubRetriever:
    """A fake backend that returns a fixed RetrievalResult regardless of
    query, so tests can drive HybridRetriever's fusion logic directly."""

    def __init__(self, name: str, result: RetrievalResult) -> None:
        self.name = name
        self._result = result

    def retrieve(self, query: str, k: int = 3) -> RetrievalResult:
        return self._result


def make_hybrid(lexical: RetrievalResult, semantic: RetrievalResult) -> HybridRetriever:
    """Builds a HybridRetriever with stub backends, bypassing __init__ so no
    real corpus is loaded and no embedding model is constructed."""
    hybrid = HybridRetriever.__new__(HybridRetriever)
    hybrid._bm25 = StubRetriever("bm25", lexical)
    hybrid._vector = StubRetriever("vector", semantic)
    return hybrid


def test_stub_both_abstain_returns_abstained_with_no_chunks():
    lexical = RetrievalResult(
        chunks=[Chunk(doc_id="a", text="a", score=0.1, retriever="bm25")],
        abstained=True,
        needs_llm_check=False,
    )
    semantic = RetrievalResult(
        chunks=[Chunk(doc_id="b", text="b", score=0.1, retriever="vector")],
        abstained=True,
        needs_llm_check=False,
    )
    result = make_hybrid(lexical, semantic).retrieve("q")
    assert result.abstained is True
    assert result.chunks == []


def test_stub_one_abstains_one_confident_does_not_abstain():
    """Pins the `and`: if it were `or`, this would abstain too."""
    lexical = RetrievalResult(
        chunks=[Chunk(doc_id="off-topic", text="off", score=0.4, retriever="bm25")],
        abstained=True,
        needs_llm_check=False,
    )
    semantic = RetrievalResult(
        chunks=[Chunk(doc_id="good-doc", text="good", score=0.6, retriever="vector")],
        abstained=False,
        needs_llm_check=False,
    )
    result = make_hybrid(lexical, semantic).retrieve("q")
    assert result.abstained is False
    assert result.chunks != []


def test_stub_abstaining_backend_contributes_no_document_to_output():
    """Regression test for the tie-and-win bug: an abstaining backend must
    not place any of its documents in the fused output, even though the
    other backend is confident. Fails against the old fusion logic, which
    fused (lexical, semantic) unconditionally and let the abstaining
    backend's rank-1 doc tie (and, via stable sort, outrank) the genuine
    match."""
    lexical = RetrievalResult(
        chunks=[Chunk(doc_id="off-topic", text="off", score=0.4, retriever="bm25")],
        abstained=True,
        needs_llm_check=False,
    )
    semantic = RetrievalResult(
        chunks=[Chunk(doc_id="good-doc", text="good", score=0.6, retriever="vector")],
        abstained=False,
        needs_llm_check=False,
    )
    result = make_hybrid(lexical, semantic).retrieve("q")
    assert all(chunk.doc_id != "off-topic" for chunk in result.chunks)
    assert result.chunks[0].doc_id == "good-doc"


def test_stub_one_abstains_contributing_backend_needing_llm_check_sets_it_on_hybrid():
    """Task 6 removed the grey band: a backend's needs_llm_check is now just
    `not abstained` (everything surviving its floor gets an LLM relevance
    check). Hybrid still just ORs this across whichever backends contributed
    -- pinned here with stub results so it doesn't depend on either backend's
    actual floor placement."""
    lexical = RetrievalResult(
        chunks=[Chunk(doc_id="off-topic", text="off", score=0.4, retriever="bm25")],
        abstained=True,
        needs_llm_check=False,
    )
    semantic = RetrievalResult(
        chunks=[Chunk(doc_id="good-doc", text="good", score=0.3, retriever="vector")],
        abstained=False,
        needs_llm_check=True,
    )
    result = make_hybrid(lexical, semantic).retrieve("q")
    assert result.needs_llm_check is True


def test_stub_rrf_arithmetic_and_ordering():
    """A document ranked 1 in both lists scores 1/61 + 1/61; a document
    ranked 1 in only one list scores 1/61. Note a doc cannot hold rank 1 in
    both lists *and* have a second, different doc also hold rank 1 in one of
    those same two lists (rank 1 is a single slot per list) -- so the two
    facts are pinned with separate stub pairs, then a combined case checks
    that the ordering they imply actually holds when both doc kinds are
    fused together in one result."""
    # Ranked 1 in both lists: 1/61 + 1/61.
    both_result = make_hybrid(
        lexical=RetrievalResult(
            chunks=[Chunk(doc_id="both", text="b", score=9.0, retriever="bm25")],
            abstained=False, needs_llm_check=False,
        ),
        semantic=RetrievalResult(
            chunks=[Chunk(doc_id="both", text="b", score=0.9, retriever="vector")],
            abstained=False, needs_llm_check=False,
        ),
    ).retrieve("q")
    assert both_result.chunks[0].score == pytest.approx(1 / 61 + 1 / 61)

    # Ranked 1 in exactly one list (absent from the other): 1/61.
    solo_result = make_hybrid(
        lexical=RetrievalResult(
            chunks=[Chunk(doc_id="solo", text="s", score=9.0, retriever="bm25")],
            abstained=False, needs_llm_check=False,
        ),
        semantic=RetrievalResult(chunks=[], abstained=False, needs_llm_check=False),
    ).retrieve("q")
    assert solo_result.chunks[0].score == pytest.approx(1 / 61)

    # The ordering that follows: a doc scoring 2/61 outranks one scoring
    # 1/61, so when both appear together the double-counted doc sorts first.
    combined_result = make_hybrid(
        lexical=RetrievalResult(
            chunks=[Chunk(doc_id="both", text="b", score=9.0, retriever="bm25")],
            abstained=False, needs_llm_check=False,
        ),
        semantic=RetrievalResult(
            chunks=[
                Chunk(doc_id="both", text="b", score=0.9, retriever="vector"),
                Chunk(doc_id="solo", text="s", score=0.1, retriever="vector"),
            ],
            abstained=False, needs_llm_check=False,
        ),
    ).retrieve("q")
    assert [chunk.doc_id for chunk in combined_result.chunks] == ["both", "solo"]
    assert combined_result.chunks[0].score > combined_result.chunks[1].score

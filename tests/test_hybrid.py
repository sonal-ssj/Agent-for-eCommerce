import pytest

from agent.knowledge.hybrid import HybridRetriever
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

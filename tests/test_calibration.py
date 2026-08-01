import pytest

from agent.knowledge.bm25 import TAU_FLOOR as BM25_FLOOR
from agent.knowledge.retriever import build_retriever
from agent.knowledge.vector import TAU_FLOOR as VECTOR_FLOOR

CORPUS = "agent/knowledge/corpus"

COVERED = [
    "how long do I have to get a refund?",
    "my package is five days late, do I get anything?",
    "my account was suspended, can I appeal?",
    "can I cancel my subscription and get my money back?",
    "the item arrived broken, what do I do?",
]
EASY_UNCOVERED = [
    "who pays international customs and import duties?",
    "do you offer corporate volume discounts?",
]
HARD_UNCOVERED = [
    "do I pay extra fees on a package shipped from abroad?",
    "can I get a refund on the customs charge for my delivery?",
    "what is the restocking fee for an international return?",
]


def test_floors_are_non_negative():
    assert BM25_FLOOR >= 0.0
    assert VECTOR_FLOOR >= 0.0


def test_no_grey_band_constants_remain():
    """TAU_HIGH is gone — there is no upper threshold any more."""
    import agent.knowledge.bm25 as bm25
    import agent.knowledge.vector as vector
    assert not hasattr(bm25, "TAU_HIGH")
    assert not hasattr(vector, "TAU_HIGH")
    assert not hasattr(bm25, "TAU_LOW")
    assert not hasattr(vector, "TAU_LOW")


@pytest.mark.parametrize("name", ["bm25", "vector", "hybrid"])
@pytest.mark.parametrize("question", COVERED)
def test_covered_questions_survive_the_floor(name, question):
    """The floor must never abstain on a real question — that failure is
    unrecoverable, because no LLM check runs after it."""
    assert not build_retriever(name, CORPUS).retrieve(question).abstained


@pytest.mark.parametrize("name", ["bm25", "vector", "hybrid"])
@pytest.mark.parametrize("question", COVERED)
def test_surviving_results_are_marked_for_the_llm_check(name, question):
    assert build_retriever(name, CORPUS).retrieve(question).needs_llm_check


@pytest.mark.parametrize("question", HARD_UNCOVERED)
def test_hard_negatives_are_documented_as_passing_the_floor(question):
    """NOT a bug — the documented limitation this task exists to record.

    Hard negatives share vocabulary with the corpus, so no floor excludes them.
    They are caught downstream by the LLM relevance check in the retrieve node.
    If this test ever starts failing, the corpus or the backends changed and
    the floor should be re-derived.
    """
    result = build_retriever("bm25", CORPUS).retrieve(question)
    assert not result.abstained
    assert result.needs_llm_check, "must reach the LLM check, which is what catches it"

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
GARBAGE = [
    "purple elephant xylophone",
    "asdfgh qwerty zxcvbn",
    "the quick brown fox jumps over the lazy dog",
    "12345 67890",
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


@pytest.mark.parametrize("question", EASY_UNCOVERED)
def test_easy_negatives_pass_the_floor_and_reach_the_llm_check(question):
    """The floor must NOT filter sensible-but-uncovered questions -- that was
    the exact goal of the design this task replaced (a score threshold cannot
    tell "shares vocabulary" from "is answered by"). Easy negatives are meant
    to pass the floor just like hard negatives do; the LLM relevance check is
    what is supposed to catch them, not the floor.
    """
    result = build_retriever("bm25", CORPUS).retrieve(question)
    assert not result.abstained
    assert result.needs_llm_check, "must reach the LLM check, which is what catches it"


@pytest.mark.parametrize("question", GARBAGE)
def test_garbage_abstains_at_the_vector_floor(question):
    """This is the test that pins the floor's existence on vector: it fails
    if TAU_FLOOR were 0.0. Garbage (non-question strings) scores well below
    the vector floor (measured max 0.1081 against TAU_FLOOR = 0.21), so it is
    caught here rather than spent on an LLM call.
    """
    result = build_retriever("vector", CORPUS).retrieve(question)
    assert result.abstained


@pytest.mark.parametrize("question", GARBAGE)
def test_bm25_floor_of_zero_cannot_exclude_anything(question):
    """Documents a real, measured consequence of BM25's TAU_FLOOR, not a bug.

    One garbage string -- "the quick brown fox jumps over the lazy dog" --
    scores 2.2176 on BM25 (see scripts/calibrate_thresholds.py output), higher
    than 4 of 5 real covered questions, because BM25 does no stopword removal
    and "over" happens to be rare across this 8-document corpus while
    appearing twice in shipping-delays.md. That single measurement forces
    garbage and covered scores to overlap on BM25, so per the calibration
    rule ("if garbage and covered overlap, set the floor to 0.0 and let the
    LLM check carry everything") TAU_FLOOR = 0.0 here.

    A direct consequence, not chosen deliberately but following mechanically
    from that floor value: BM25 scores are always >= 0, so `score < 0.0` can
    never be true. BM25 cannot abstain on ANY input any more -- not just this
    pangram, literally every possible query, including strings with zero
    token overlap with the corpus. This test pins that reality rather than
    asserting the (impossible-to-satisfy) "garbage abstains on bm25" shape
    used for vector above. See the Task 6 report addendum for the full
    finding and its cascading effect on HybridRetriever's pre-fusion
    abstention, which requires BOTH backends to abstain and can therefore
    also never fire through the real corpus under current calibration.
    """
    result = build_retriever("bm25", CORPUS).retrieve(question)
    assert not result.abstained

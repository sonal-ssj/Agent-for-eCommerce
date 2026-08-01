import pytest

from agent.knowledge.vector import VectorRetriever

CORPUS = "agent/knowledge/corpus"


@pytest.fixture(scope="module")
def retriever():
    return VectorRetriever(CORPUS)


def test_name(retriever):
    assert retriever.name == "vector"


def test_refund_question_retrieves_refund_doc(retriever):
    result = retriever.retrieve("how long do I have to get my money back?")
    assert result.chunks[0].doc_id == "refund-eligibility"


def test_handles_a_synonym_bm25_would_miss(retriever):
    # "parcel" appears in no document; BM25 has no term to match on.
    result = retriever.retrieve("my parcel never turned up")
    assert result.chunks[0].doc_id in {"lost-package", "shipping-delays"}


def test_scores_are_bounded_similarities(retriever):
    result = retriever.retrieve("refund")
    assert all(-1.0 <= c.score <= 1.0 for c in result.chunks)


def test_uncovered_question_scores_below_covered_one(retriever):
    covered = retriever.retrieve("how long do I have to get a refund?").chunks[0].score
    uncovered = retriever.retrieve("who pays international customs and import duties?").chunks[0].score
    assert uncovered < covered


def test_two_instances_in_same_process_both_work():
    # Regression test: EphemeralClient() shares backend state across
    # instances within one process, so a fixed collection name would
    # collide the moment a second VectorRetriever is constructed (as
    # HybridRetriever will do in Task 5). Deliberately does NOT use the
    # module-scoped `retriever` fixture above, since that fixture only ever
    # builds one instance and would mask the bug.
    first = VectorRetriever(CORPUS)
    second = VectorRetriever(CORPUS)

    query = "how long do I have to get my money back?"
    assert first.retrieve(query).chunks[0].doc_id == "refund-eligibility"
    assert second.retrieve(query).chunks[0].doc_id == "refund-eligibility"

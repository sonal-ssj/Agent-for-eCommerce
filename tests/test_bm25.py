from agent.knowledge.bm25 import BM25Retriever

CORPUS = "agent/knowledge/corpus"


def retriever():
    return BM25Retriever(CORPUS)


def test_name():
    assert retriever().name == "bm25"


def test_corpus_has_eight_docs():
    assert len(retriever().doc_ids()) == 8


def test_refund_question_retrieves_refund_doc():
    result = retriever().retrieve("how long do I have to get a refund?")
    assert result.chunks[0].doc_id == "refund-eligibility"


def test_shipping_delay_question_retrieves_delay_doc():
    result = retriever().retrieve("my package is five days late, do I get anything?")
    assert result.chunks[0].doc_id == "shipping-delays"


def test_suspension_question_retrieves_appeals_doc():
    result = retriever().retrieve("my account was suspended, can I appeal?")
    assert result.chunks[0].doc_id == "account-suspension-appeals"


def test_uncovered_question_scores_far_below_covered_one():
    r = retriever()
    covered = r.retrieve("how long do I have to get a refund?").chunks[0].score
    uncovered = r.retrieve("who pays international customs and import duties?").chunks[0].score
    assert uncovered < covered / 2, (
        f"covered={covered:.3f} uncovered={uncovered:.3f} — "
        "the gap must be wide enough to place a threshold between them"
    )


def test_retrieve_respects_k():
    assert len(retriever().retrieve("refund", k=2).chunks) == 2

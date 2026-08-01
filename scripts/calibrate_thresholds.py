"""Print top-1 scores per backend so TAU_FLOOR is set from measurement.

The floor's ONLY job is skipping the LLM relevance call when nothing was
retrieved at all. It is deliberately conservative: a false abstain from the
floor is unrecoverable (no LLM check follows it), while a false pass costs one
cheap call. Bias it low.

Run:  PYTHONPATH=. .venv/bin/python scripts/calibrate_thresholds.py
"""
from agent.knowledge.retriever import build_retriever

CORPUS = "agent/knowledge/corpus"

COVERED = [
    "how long do I have to get a refund?",
    "my package is five days late, do I get anything?",
    "my account was suspended, can I appeal?",
    "can I cancel my subscription and get my money back?",
    "the item arrived broken, what do I do?",
]

# Easy negatives: share little or no vocabulary with the corpus.
EASY_UNCOVERED = [
    "who pays international customs and import duties?",
    "do you offer corporate volume discounts?",
]

# Hard negatives: about a covered topic, asking something genuinely uncovered.
# These are what the LLM relevance check exists to catch — the floor cannot.
HARD_UNCOVERED = [
    "can I pay in cryptocurrency?",
    "do I pay extra fees on a package shipped from abroad?",
    "can I get a refund on the customs charge for my delivery?",
    "what is the restocking fee for an international return?",
]


def main() -> None:
    for name in ("bm25", "vector"):
        retriever = build_retriever(name, CORPUS)
        print(f"\n=== {name} ===")
        buckets = {}
        for label, questions in (
            ("COVERED", COVERED), ("EASY-NEG", EASY_UNCOVERED), ("HARD-NEG", HARD_UNCOVERED)
        ):
            buckets[label] = []
            for question in questions:
                result = retriever.retrieve(question)
                score = result.chunks[0].score if result.chunks else 0.0
                doc = result.chunks[0].doc_id if result.chunks else "-"
                buckets[label].append(score)
                print(f"  {label:9} {score:7.4f}  {doc:30}  {question}")
        print(f"  --> lowest covered   : {min(buckets['COVERED']):.4f}")
        print(f"  --> highest easy-neg : {max(buckets['EASY-NEG']):.4f}")
        print(f"  --> highest hard-neg : {max(buckets['HARD-NEG']):.4f}   <- floor CANNOT catch these")
        print(f"  --> suggested TAU_FLOOR (well below lowest covered, above easy-neg): "
              f"{max(buckets['EASY-NEG']) + (min(buckets['COVERED']) - max(buckets['EASY-NEG'])) * 0.25:.2f}")


if __name__ == "__main__":
    main()

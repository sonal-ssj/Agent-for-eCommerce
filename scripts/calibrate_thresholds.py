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

# Easy negatives: share little or no vocabulary with the corpus. These are
# sensible questions that happen to be uncovered -- under this design they are
# SUPPOSED to pass the floor and be caught by the LLM relevance check, so the
# floor must NOT be calibrated against them (that would just re-encode the
# abandoned "separate covered from uncovered by score" goal).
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

# Garbage: not questions about anything. This is the ONLY bucket the floor
# should be calibrated against -- "nothing retrieved at all" is the sole
# failure mode a raw top-1 score can reliably detect.
GARBAGE = [
    "purple elephant xylophone",
    "asdfgh qwerty zxcvbn",
    "the quick brown fox jumps over the lazy dog",
    "12345 67890",
]


def main() -> None:
    for name in ("bm25", "vector"):
        retriever = build_retriever(name, CORPUS)
        print(f"\n=== {name} ===")
        buckets = {}
        for label, questions in (
            ("COVERED", COVERED), ("EASY-NEG", EASY_UNCOVERED),
            ("HARD-NEG", HARD_UNCOVERED), ("GARBAGE", GARBAGE),
        ):
            buckets[label] = []
            for question in questions:
                result = retriever.retrieve(question)
                score = result.chunks[0].score if result.chunks else 0.0
                doc = result.chunks[0].doc_id if result.chunks else "-"
                buckets[label].append(score)
                print(f"  {label:9} {score:7.4f}  {doc:30}  {question}")
        lowest_covered = min(buckets["COVERED"])
        highest_garbage = max(buckets["GARBAGE"])
        print(f"  --> lowest covered   : {lowest_covered:.4f}")
        print(f"  --> highest easy-neg : {max(buckets['EASY-NEG']):.4f}   <- floor should NOT exclude these")
        print(f"  --> highest hard-neg : {max(buckets['HARD-NEG']):.4f}   <- floor CANNOT catch these")
        print(f"  --> highest garbage  : {highest_garbage:.4f}   <- floor SHOULD catch these")
        if highest_garbage >= lowest_covered:
            print("  --> garbage and covered scores OVERLAP: no floor can separate them; "
                  "suggested TAU_FLOOR = 0.00 (let the LLM check carry everything)")
        else:
            # 25% of the way from the garbage ceiling to the lowest real
            # question, biased low: a false abstain here is unrecoverable
            # (no LLM check follows it), a false pass costs one cheap call.
            suggested = highest_garbage + (lowest_covered - highest_garbage) * 0.25
            print(f"  --> suggested TAU_FLOOR (above garbage, far below lowest covered): {suggested:.2f}")


if __name__ == "__main__":
    main()

"""LLM-as-judge groundedness rubric for the order-support agent.

A fact-checking rubric, not a vague "rate this response 0-10" one -- the
lesson the reference repo's own README calls out: a vague rubric misses
fabrication, while "does every factual claim in the response actually appear
in the reference" catches it. The reference text is always pulled from real
fixture data (an order record, an account record, or a corpus policy doc's
literal text) -- never from anything the agent itself said, or the judge
would just be grading the agent against its own claims.

`judge_groundedness` reuses `llm_gateway.call_llm_sync` directly (no new
dependency) and returns an int 0-10.

`main()` runs the judge 3 times per ticket, on the 5 retrieval/lookup-bearing
tickets named in the design doc (tickets 2, 3, 4, 5, 9 from eval.fixtures),
and prints all 3 scores plus the average per ticket -- 3 runs because the
design doc's own justification (and the assignment's section on common
pitfalls) is that judge scoring is itself non-deterministic; a single run
can't distinguish a flaky judge call from a real groundedness problem.

This needs a live LLM key to produce real numbers: it runs the real agent to
get a real response to judge, then calls the real judge model 3 times. There
is no way to produce a meaningful score without both of those being real.
"""
import argparse
import re
import statistics
import tempfile
from pathlib import Path

from agent.cli import ACCOUNTS_FIXTURE, CORPUS, DEFAULT_MODEL, ORDERS_FIXTURE
from agent.data.stores import JsonAccountStore, JsonOrderStore
from eval.fixtures import TICKETS
from eval.trajectory_eval import run_ticket
from llm_gateway import call_llm_sync

# The 5 retrieval/lookup-bearing tickets named in the design doc's judge
# section (eval/fixtures.py ids 2, 3, 4, 5, 9) -- the ones where the agent's
# answer is supposed to be grounded in a specific, checkable real record or
# policy doc, as opposed to e.g. ticket 6 (out_of_scope) which has no
# grounding to check, or ticket 7/8 (gate DENY/ESCALATE) which never reach an
# answer worth fact-checking.
JUDGED_TICKET_IDS = [2, 3, 4, 5, 9]

RUNS_PER_TICKET = 3

RUBRIC = """You are a strict fact-checker for a customer-support agent's response.

You will be given:
- REFERENCE: the ground-truth facts (an order record, an account record,
  and/or the literal text of a policy document).
- RESPONSE: what the support agent told the customer.

Score how well the RESPONSE is grounded in REFERENCE, on a scale of 0 to 10:
- 10: every factual claim in RESPONSE (order status, dates, policy terms,
  account standing, etc.) is directly supported by REFERENCE.
- 0: RESPONSE contradicts REFERENCE, or invents facts REFERENCE does not
  contain (a fabricated date, a policy term not in the retrieved text, a
  made-up account standing).
- Deduct heavily for ANY unsupported factual claim, even if the overall tone
  or recommendation seems reasonable. A response can sound helpful and still
  score low if it states something REFERENCE never said.
- Do not reward the response for being polite, well-written, or plausible --
  only for being factually supported by REFERENCE.

Reply with ONLY the integer score (0-10), nothing else."""

# Matches a 1-2 digit integer at (or right at the start of, allowing leading
# whitespace) the beginning of the reply. Deliberately NOT "any digits
# anywhere in the text": a judge that ignores the "ONLY the integer"
# instruction and replies "score: 7 out of 10" must be treated as a
# malformed response, not silently parsed into some other number (naive
# digit-concatenation would read that reply as "710", clamped to 10 --
# wrong, and not even visible as wrong).
_SCORE_RE = re.compile(r"\s*(\d{1,2})\b")


def parse_score(text: str) -> int:
    """Extracts the leading integer score from a judge's reply, 0-10.
    Raises ValueError if the reply doesn't start with a bare integer."""
    match = _SCORE_RE.match(text)
    if not match:
        raise ValueError(f"expected a leading integer score, got: {text!r}")
    return max(0, min(10, int(match.group(1))))


def judge_groundedness(ticket: dict, response_text: str, reference_text: str,
                       model: str) -> int:
    """Scores `response_text` for factual groundedness in `reference_text`,
    0-10. Raises if the judge model doesn't return a parseable integer --
    silently defaulting a bad judge response to some fixed score would hide
    a broken judge call behind a plausible-looking number."""
    prompt = (
        f"Ticket: {ticket['message']}\n\n"
        f"REFERENCE:\n{reference_text}\n\n"
        f"RESPONSE:\n{response_text}"
    )
    result = call_llm_sync(
        messages=[{"role": "system", "content": RUBRIC},
                  {"role": "user", "content": prompt}],
        model=model,
    )
    try:
        return parse_score(result.text)
    except ValueError as exc:
        raise ValueError(f"judge model {model!r} returned a non-numeric score: "
                         f"{result.text!r}") from exc


def _reference_text_for(ticket_id: int, orders: JsonOrderStore,
                        accounts: JsonAccountStore, corpus_dir: str) -> str:
    """Builds the ground-truth reference text for one judged ticket from
    real fixture/corpus data only -- never from the agent's own answer.
    Mapping is hand-built per ticket (not generic) because each ticket names
    a specific real order/account/doc in eval/fixtures.py."""

    def doc_text(doc_id: str) -> str:
        return Path(corpus_dir, f"{doc_id}.md").read_text()

    def order_text(order_id: str) -> str:
        order = orders.get(order_id)
        return (f"Order {order.order_id}: status={order.status}, "
                f"items={order.items}, delivery_date={order.delivery_date}, "
                f"customer_id={order.customer_id}")

    def account_text(customer_id: str) -> str:
        account = accounts.get(customer_id)
        return (f"Account {account.customer_id}: standing={account.standing}, "
                f"order_count={account.order_count}, member_since={account.member_since}")

    if ticket_id == 2:  # delivery_issue, ORD-9001, shipping-delays.md
        return order_text("ORD-9001") + "\n\n" + doc_text("shipping-delays")
    if ticket_id == 3:  # refund_request, ORD-9002, refund-eligibility.md
        return order_text("ORD-9002") + "\n\n" + doc_text("refund-eligibility")
    if ticket_id == 4:  # subscription_account, subscription-cancellation.md (no order)
        return doc_text("subscription-cancellation")
    if ticket_id == 5:  # account_status, CUST-01 (no doc retrieval expected)
        return account_text("CUST-01")
    if ticket_id == 9:  # flagged_account_delivery, ORD-9003, shipping-delays.md
        return order_text("ORD-9003") + "\n\n" + doc_text("shipping-delays")
    raise ValueError(f"no reference-text mapping for judged ticket id {ticket_id}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LLM-as-judge groundedness scoring for the order-support agent")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="Model used for BOTH running the agent and judging its answer")
    parser.add_argument("--retriever", default="hybrid", choices=["bm25", "vector", "hybrid"])
    args = parser.parse_args()

    orders = JsonOrderStore(ORDERS_FIXTURE)
    accounts = JsonAccountStore(ACCOUNTS_FIXTURE)

    tickets_by_id = {t["id"]: t for t in TICKETS}

    with tempfile.TemporaryDirectory(prefix="judge_eval_") as tmp_dir:
        for ticket_id in JUDGED_TICKET_IDS:
            ticket = tickets_by_id[ticket_id]
            trace_path = str(Path(tmp_dir) / f"ticket-{ticket_id}.jsonl")
            run_result = run_ticket(ticket, args.model, args.retriever, trace_path)
            response_text = run_result["answer"]
            reference_text = _reference_text_for(ticket_id, orders, accounts, CORPUS)

            print(f"\nTicket {ticket_id} ({ticket['type']}): {ticket['message']!r}")
            if run_result["error"]:
                print(f"  agent run failed: {run_result['error']} -- skipping judge scoring")
                continue
            print(f"  agent response: {response_text!r}")

            scores = [judge_groundedness(ticket, response_text, reference_text, args.model)
                     for _ in range(RUNS_PER_TICKET)]
            print(f"  judge scores ({RUNS_PER_TICKET} runs): {scores}  "
                  f"average: {statistics.mean(scores):.2f}")


if __name__ == "__main__":
    main()

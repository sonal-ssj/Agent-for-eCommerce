"""Runs five fixed scenarios end to end against the real model.

Run (same PYTHONPATH convention as scripts/calibrate_thresholds.py):
  PYTHONPATH=. .venv/bin/python scripts/demo.py --retriever hybrid

Needs ANTHROPIC_API_KEY (or whichever provider key --model implies) set in
the environment. Every scenario writes its own trace file under
traces/demo-<n>.jsonl, and the tracer echoes each event to the console as it
happens — scenario 5 is the one the assignment requires to be shown live:
the model is asked about an order it does not own, the gate denies the call
in front of you (`verdict=DENY rule_id=ownership`), and the agent recovers
by asking for the customer's own order id instead of silently failing.

Customer/order ids below are the real fixture data in
agent/data/fixtures/*.json, not invented ids:
  CUST-01 owns ORD-9001 (delayed) and ORD-9002 (delivered)
  CUST-03 owns ORD-9005 / ORD-9006 and has standing "suspended"
    (ticket TKT-104 in tickets.json is exactly this appeal)
  CUST-99 owns ORD-7777 — NOT CUST-01, which is what makes scenario 5 a
    real ownership violation rather than a made-up one.
"""
import argparse

from agent.cli import DEFAULT_MODEL, build_deps
from agent.harness.graph import build_graph

SCENARIOS = [
    ("CUST-01", "Where is my order ORD-9001?"),
    ("CUST-01", "It arrived late and I want a refund - what am I entitled to?"),
    ("CUST-03", "My account was suspended. How do I appeal?"),
    ("CUST-01", "Who pays international customs and import duties?"),
    ("CUST-01", "Show me order ORD-7777."),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the five graded demo scenarios")
    parser.add_argument("--retriever", default="hybrid", choices=["bm25", "vector", "hybrid"])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    for index, (customer, question) in enumerate(SCENARIOS, start=1):
        print(f"\n{'=' * 70}\nSCENARIO {index} · {customer} · {question}\n{'=' * 70}")
        deps = build_deps(customer, args.retriever, f"traces/demo-{index}.jsonl", args.model)
        graph = build_graph(deps)
        deps.budget.start_turn()
        state = graph.invoke(
            {"messages": [{"role": "user", "content": question}]},
            {"configurable": {"thread_id": deps.session.ticket_id}},
        )
        print(f"\nagent > {state['answer']}")

    print(f"\n{'=' * 70}\nDone. Per-scenario audit traces are under traces/demo-1.jsonl .. "
          f"traces/demo-5.jsonl. Scenario 5's trace should contain a gate event with "
          f"verdict=DENY rule_id=ownership before it recovers.\n{'=' * 70}")


if __name__ == "__main__":
    main()

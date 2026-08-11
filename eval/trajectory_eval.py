"""Trajectory eval / CI regression gate for the order-support agent.

Runs each ticket in eval.fixtures.TICKETS through the REAL graph -- the same
`build_deps` + `build_graph` wiring as `agent/cli.py`/`agent/gradio_app.py`,
never a mock harness -- and checks every one of that ticket's
`required_trajectory` predicates against the real events written by
`deps.tracer` (agent/observability/trace.py). A ticket passes only if ALL of
its predicates each match at least one real trace event.

This needs a working LLM key (ANTHROPIC_API_KEY, or whichever provider
--model implies) to produce real numbers -- it makes real graph.invoke calls,
same as `python -m agent.cli` would. There is no mocking here: a trajectory
eval that mocked the LLM couldn't tell you whether the model actually calls
the right tool or reads the right doc, which is the entire point.

Usage:
    python -m eval.trajectory_eval
    python -m eval.trajectory_eval --model anthropic/claude-sonnet-5 --retriever hybrid
    python -m eval.trajectory_eval --update-baseline
    python -m eval.trajectory_eval --threshold 20
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from agent.cli import DEFAULT_MODEL, build_deps
from agent.harness.graph import build_graph
from agent.observability.langfuse_handler import build_callbacks

BASELINE_PATH = Path(__file__).parent / "baseline.json"
DEFAULT_THRESHOLD_POINTS = 20.0


def _predicate_matches(events: list[dict], predicate: dict) -> bool:
    """True if `predicate` (or its negation, via "absent") holds against
    `events`. See eval/fixtures.py's module docstring for the exact
    semantics (partial match, list-membership for list fields, "absent")."""
    absent = predicate.get("absent", False)
    criteria = {k: v for k, v in predicate.items() if k != "absent"}

    def matches_one(event: dict) -> bool:
        for key, expected in criteria.items():
            if key not in event:
                return False
            actual = event[key]
            if isinstance(actual, list):
                if isinstance(expected, list):
                    if not all(item in actual for item in expected):
                        return False
                elif expected not in actual:
                    return False
            elif actual != expected:
                return False
        return True

    matched = any(matches_one(event) for event in events)
    return (not matched) if absent else matched


def check_ticket(ticket: dict, events: list[dict]) -> dict:
    """Checks one ticket's `required_trajectory` predicates against a list of
    trace events. Pure and LLM-free -- split out from `run_ticket` so this,
    the actual call site of `_predicate_matches`, is unit-testable against a
    hand-built event list (see tests/test_trajectory_eval.py) without ever
    invoking the real graph.

    Returns {"passed": bool, "predicates": [{"predicate": ..., "matched": ...}, ...]}.
    A ticket passes only if every predicate matches (or, for an "absent"
    predicate, correctly finds no match)."""
    predicate_results = [
        {"predicate": predicate, "matched": _predicate_matches(events, predicate)}
        for predicate in ticket["required_trajectory"]
    ]
    return {"passed": all(p["matched"] for p in predicate_results),
            "predicates": predicate_results}


def run_ticket(ticket: dict, model: str, retriever: str, trace_path: str) -> dict:
    """Runs one ticket through the real graph and checks its predicates.

    Returns a result dict with pass/fail per predicate and overall, plus the
    ticket's full trace so a failure can be read back without re-running.
    Public (not prefixed with `_`) because eval/judge.py reuses it to get a
    ticket's real agent answer to judge -- the judge must score what the
    agent actually said, not a second, separately-mocked run.
    """
    result: dict[str, Any] = {
        "id": ticket["id"], "type": ticket["type"], "message": ticket["message"],
    }
    try:
        deps = build_deps(ticket["customer_id"], retriever, trace_path, model)
        graph = build_graph(deps)
        config = {"configurable": {"thread_id": deps.session.ticket_id},
                  "callbacks": build_callbacks()}
        deps.budget.start_turn()
        state = graph.invoke(
            {"messages": [{"role": "user", "content": ticket["message"]}]}, config)
        events = deps.tracer.events()
        checked = check_ticket(ticket, events)
        result["passed"] = checked["passed"]
        result["predicates"] = checked["predicates"]
        result["events"] = events
        result["answer"] = state.get("answer", "")
        result["error"] = None
    except Exception as exc:  # noqa: BLE001 -- a single ticket's real-API
        # failure (rate limit, transient network error, bad key) must not
        # take the whole suite down; it must fail THAT ticket and keep going,
        # so a CI run reports every ticket instead of stopping at the first.
        result["passed"] = False
        result["predicates"] = [
            {"predicate": predicate, "matched": False}
            for predicate in ticket["required_trajectory"]
        ]
        result["events"] = []
        result["answer"] = ""
        result["error"] = repr(exc)
    return result


def run_suite(model: str | None = None, retriever: str = "hybrid") -> dict:
    """Runs every fixture ticket through the real graph and returns
    {"pass_rate": float (0-100), "results": [...]}.

    Each ticket gets its own fresh Tracer writing to its own temp path, so
    trace files never collide across tickets within one run.
    """
    from eval.fixtures import TICKETS  # local import: keeps `python -m
    # eval.trajectory_eval --help` fast and avoids import-order surprises
    # for callers that only want _predicate_matches.

    model = model or DEFAULT_MODEL
    results = []
    with tempfile.TemporaryDirectory(prefix="trajectory_eval_") as tmp_dir:
        for ticket in TICKETS:
            trace_path = str(Path(tmp_dir) / f"ticket-{ticket['id']}.jsonl")
            results.append(run_ticket(ticket, model, retriever, trace_path))

    pass_count = sum(1 for r in results if r["passed"])
    pass_rate = 100.0 * pass_count / len(results) if results else 0.0
    return {"pass_rate": pass_rate, "results": results}


def _load_baseline() -> dict:
    if not BASELINE_PATH.exists():
        return {"pass_rate": 0.0}
    try:
        return json.loads(BASELINE_PATH.read_text())
    except json.JSONDecodeError:
        return {"pass_rate": 0.0}


def _print_report(suite: dict) -> None:
    for r in suite["results"]:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"[{status}] ticket {r['id']} ({r['type']}): {r['message']!r}")
        if r["error"]:
            print(f"         error: {r['error']}")
        for p in r["predicates"]:
            mark = "ok" if p["matched"] else "MISSING"
            print(f"         required {p['predicate']} -> {mark}")
    print(f"\nPass rate: {suite['pass_rate']:.1f}/100 "
          f"({sum(1 for r in suite['results'] if r['passed'])}/{len(suite['results'])} tickets)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Trajectory eval / CI regression gate for the order-support agent")
    parser.add_argument("--model", default=None,
                        help=f"Provider-prefixed model string for llm_gateway "
                             f"(default: {DEFAULT_MODEL})")
    parser.add_argument("--retriever", default="hybrid", choices=["bm25", "vector", "hybrid"])
    parser.add_argument("--update-baseline", action="store_true",
                        help="Write this run's pass rate to eval/baseline.json "
                             "instead of comparing against it")
    parser.add_argument("--threshold", type=float,
                        default=float(os.environ.get("REGRESSION_THRESHOLD_POINTS",
                                                      DEFAULT_THRESHOLD_POINTS)),
                        help="Max allowed drop in pass-rate points below the committed "
                             "baseline before the gate fails (default: "
                             "$REGRESSION_THRESHOLD_POINTS or 20)")
    args = parser.parse_args()

    suite = run_suite(model=args.model, retriever=args.retriever)
    _print_report(suite)

    if args.update_baseline:
        BASELINE_PATH.write_text(json.dumps({"pass_rate": suite["pass_rate"]}, indent=2) + "\n")
        print(f"\nBaseline updated: {suite['pass_rate']:.1f}")
        return

    baseline = _load_baseline()
    if baseline.get("pass_rate", 0.0) == 0.0:
        # No real baseline committed yet -- report only, don't fail the gate.
        # A real baseline can only be written by a real run with a real key
        # (--update-baseline); until then there is nothing to regress AGAINST.
        print("\nNo committed baseline yet (eval/baseline.json pass_rate is 0.0) -- "
              "nothing to compare against, not failing the gate.")
        return

    drop = baseline["pass_rate"] - suite["pass_rate"]
    print(f"\nBaseline: {baseline['pass_rate']:.1f}   Current: {suite['pass_rate']:.1f}   "
          f"Drop: {drop:.1f}   Threshold: {args.threshold:.1f}")
    if drop > args.threshold:
        print("REGRESSION GATE FAILED: pass rate dropped more than the allowed threshold.")
        sys.exit(1)
    print("Regression gate passed.")


if __name__ == "__main__":
    main()

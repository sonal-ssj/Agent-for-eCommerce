"""Before/after report for the AGENT_SKIP_GROUNDING_CHECK regression toggle.

Runs eval.trajectory_eval.run_suite twice -- once with the flag unset/false
(today's correct behavior), once with it forced "true" (the regression:
`retrieve`'s LLM relevance check is skipped entirely, see
agent/harness/nodes.py) -- and prints both pass rates plus exactly which
ticket IDs flipped pass/fail status between the two runs.

`agent.harness.nodes.SKIP_GROUNDING_CHECK` is read from the environment ONCE
at module import time (see nodes.py's module docstring), so merely setting
os.environ within an already-running process does nothing to a module
that's already been imported -- retrieve() reads the module-level constant,
not the environment, on every call. This script therefore sets both: the env
var itself (for realism, and so anything that shells out and re-imports
fresh would see it too) and the already-imported module's constant directly
(the same mechanism tests/test_nodes.py's monkeypatch-based tests use),
restoring both to their original values afterward even if a run raises.

This needs a live LLM key to produce real numbers, same as
eval/trajectory_eval.py and eval/judge.py -- it runs the real graph twice.
"""
import os

from agent.harness import nodes
from eval.trajectory_eval import run_suite

ENV_VAR = "AGENT_SKIP_GROUNDING_CHECK"


def _run_with_flag(flag_on: bool) -> dict:
    original_env = os.environ.get(ENV_VAR)
    original_flag = nodes.SKIP_GROUNDING_CHECK
    try:
        if flag_on:
            os.environ[ENV_VAR] = "true"
        else:
            os.environ.pop(ENV_VAR, None)
        nodes.SKIP_GROUNDING_CHECK = flag_on
        return run_suite()
    finally:
        if original_env is None:
            os.environ.pop(ENV_VAR, None)
        else:
            os.environ[ENV_VAR] = original_env
        nodes.SKIP_GROUNDING_CHECK = original_flag


def main() -> None:
    print(f"Running with {ENV_VAR} unset (correct, current behavior)...")
    before = _run_with_flag(False)
    print(f"  pass rate: {before['pass_rate']:.1f}")

    print(f"\nRunning with {ENV_VAR}=true (the regression: grounding check skipped)...")
    after = _run_with_flag(True)
    print(f"  pass rate: {after['pass_rate']:.1f}")

    before_by_id = {r["id"]: r["passed"] for r in before["results"]}
    after_by_id = {r["id"]: r["passed"] for r in after["results"]}
    flipped = sorted(tid for tid in before_by_id
                     if before_by_id[tid] != after_by_id.get(tid))

    print(f"\nBefore pass rate: {before['pass_rate']:.1f}   "
          f"After pass rate: {after['pass_rate']:.1f}")
    if flipped:
        print(f"Tickets that flipped pass/fail status: {flipped}")
        for tid in flipped:
            print(f"  ticket {tid}: before={'PASS' if before_by_id[tid] else 'FAIL'} "
                  f"-> after={'PASS' if after_by_id[tid] else 'FAIL'}")
    else:
        print("No ticket changed pass/fail status.")


if __name__ == "__main__":
    main()

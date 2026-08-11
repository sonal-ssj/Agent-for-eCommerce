"""Assignment 2 Phase 1 evaluation package.

- `eval.fixtures` -- the 10-ticket trajectory-eval fixture set.
- `eval.trajectory_eval` -- runs each ticket through the real graph and
  checks required-trajectory predicates against the real trace events.
- `eval.judge` -- an LLM-as-judge groundedness rubric for a subset of
  retrieval-bearing tickets.
- `eval.before_after` -- runs the trajectory eval with and without the
  AGENT_SKIP_GROUNDING_CHECK regression toggle and diffs the results.
"""

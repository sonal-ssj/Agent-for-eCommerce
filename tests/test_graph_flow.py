"""End-to-end scenarios through the compiled graph, with a fake LLM.

These prove actual behaviour, not just structure — test_graph_topology.py
proves the boundary can only be reached one way; these prove that walking
that one way actually produces the right outcome for real scenarios, using
the real gate, the real tool client, and the real retriever.

Every FakeLLM response queue below accounts for the actual number of LLM
calls each node makes on the path being exercised: `classify` always calls
once; `retrieve` calls once more for its relevance check whenever it doesn't
take the "no in-scope intent" shortcut (see retrieve's docstring in nodes.py);
`decide` calls once per loop iteration. Under-provisioning the queue doesn't
fail loudly — FakeLLM just falls back to an inert default response — so the
counts here were checked against the real retriever/gate rather than assumed.
"""
import json

from llm_gateway import LLMResponse, ToolCall

from agent.harness.graph import build_graph
from tests.test_nodes import build_deps

CONFIG = {"configurable": {"thread_id": "TKT-1"}}

RELEVANT = LLMResponse(text="RELEVANT", tool_calls=[])


def _intents(**scores):
    return LLMResponse(text=json.dumps(scores), tool_calls=[])


def _tool_call(name, **args):
    return LLMResponse(text="", tool_calls=[ToolCall(name=name, arguments=args)])


def _answer(text):
    return LLMResponse(text=text, tool_calls=[])


def run(deps, question):
    graph = build_graph(deps)
    return graph.invoke({"messages": [{"role": "user", "content": question}]}, CONFIG)


def test_denied_call_is_recovered_from(tmp_path):
    """The scenario from system-design.md §11: the model asks for another
    customer's order (ORD-7777 belongs to CUST-99, this session is CUST-01),
    is refused by the real gate, retries with its own order, and answers
    grounded in the real tool result. If the gate were bypassed, the first
    lookup would silently succeed and the DENY would never appear."""
    deps = build_deps(tmp_path, [
        _intents(delivery_issue=0.8),
        RELEVANT,
        _tool_call("lookup_order", order_id="ORD-7777"),
        _tool_call("lookup_order", order_id="ORD-9001"),
        _answer("Your order is delayed, arriving 2026-08-05."),
    ])
    state = run(deps, "where is my order?")

    verdicts = [e["verdict"] for e in deps.tracer.events() if e["node"] == "gate"]
    assert verdicts == ["DENY", "ALLOW"]
    assert "2026-08-05" in state["answer"]
    # The tool layer's own alarm never fired — it would raise, not return a
    # value, if the DENY had been silently skipped.
    tool_events = [e for e in deps.tracer.events() if e["node"] == "act"]
    assert len(tool_events) == 1
    assert tool_events[0]["tool"] == "lookup_order"


def test_uncovered_question_produces_an_honest_gap(tmp_path):
    """A question classify judges entirely out of scope: retrieve abstains
    before ever calling the retriever, and decide must say so plainly rather
    than answering from general knowledge (prompts.DECIDE forbids that, but
    this proves the graph actually surfaces the honest gap end to end)."""
    deps = build_deps(tmp_path, [
        _intents(out_of_scope=0.9),
        _answer("My knowledge base does not cover customs fees."),
    ])
    state = run(deps, "who pays international customs and import duties?")

    # abstained is a plain (non-accumulating) state field; nothing downstream
    # of retrieve overwrites it, so it survives to the final state.
    assert state["abstained"] is True
    assert "does not cover" in state["answer"]
    # No tool call and no gate verdict on a path with nothing to look up.
    assert not [e for e in deps.tracer.events() if e["node"] == "act"]
    assert not [e for e in deps.tracer.events() if e["node"] == "gate"]


def test_runaway_model_terminates(tmp_path):
    """A model that keeps proposing the EXACT same tool call must not be
    allowed to call the tool over and over. Budget.record_proposal (the
    per-turn dedup guard) catches the second identical proposal and routes
    straight to escalate — so the tool is called exactly once, never ten
    times, even though ten identical responses are queued.

    Asserting `== 1` rather than `<= 5` is deliberate: if the dedup guard
    were ever removed, this same scenario would loop until the harness's
    MAX_LOOP_PER_TURN budget (5) cut it off, producing exactly 5 tool calls
    — a `<= 5` assertion would not notice that regression, `== 1` does.
    """
    deps = build_deps(tmp_path, [
        _intents(order_status=0.9),
        RELEVANT,
        *[_tool_call("lookup_order", order_id="ORD-9001") for _ in range(10)],
    ])
    state = run(deps, "where is my order?")

    tool_events = [e for e in deps.tracer.events() if e["node"] == "act"]
    assert len(tool_events) == 1
    # The queue had ten responses ready; only two were ever consumed
    # (the first proposal, then the repeat that triggers escalation) —
    # proof the loop didn't run until the fake queue was exhausted.
    assert len(deps.llm.calls) == 4  # classify, relevance check, 2 decide calls
    assert "repeated proposal" in state["answer"]


def test_grounded_answer_records_its_source(tmp_path):
    """A normal, single-lookup-free answer: decide answers straight from the
    retrieved policy text, and respond's trace event must record which
    document it was grounded in — the audit trail an operator relies on to
    tell "the model actually read refund-eligibility.md" apart from "the
    model happened to say something plausible about refunds"."""
    deps = build_deps(tmp_path, [
        _intents(refund_request=0.9),
        RELEVANT,
        _answer("You have 30 days from delivery."),
    ])
    state = run(deps, "how long do I have to get a refund?")

    respond_events = [e for e in deps.tracer.events() if e["node"] == "respond"]
    assert len(respond_events) == 1
    assert "refund-eligibility" in respond_events[0]["doc_id"]
    assert "30 days" in state["answer"]


def test_runaway_model_with_varying_proposals_terminates_via_the_loop_budget(tmp_path):
    """The companion to test_runaway_model_terminates above, which only
    exercises Budget.record_proposal's per-turn DEDUP (the model proposing
    the exact same call twice). Here the model proposes a DIFFERENT call
    every single time — search_ticket_history with a varying free-text
    query, which is never denied on ownership (search_ticket_history's
    customer_id is Injected, not model-supplied) and is never deduped
    either, since no two proposals are ever identical — so the only thing
    that can stop this loop is the harness's own MAX_LOOP_PER_TURN /
    MAX_TOOL_CALLS budget (5, see agent/harness/budget.py) actually binding
    all the way through graph.invoke.

    This also pins down a real, previously-unverified fact about the graph:
    LangGraph's own default `recursion_limit` (25 super-steps) is high enough
    that a 5-iteration harness budget resolves via a graceful ESCALATE
    verdict from the gate, never via an uncaught GraphRecursionError. That
    was confirmed by hand before this test existed (see task-13-report.md) —
    if MAX_LOOP_PER_TURN or MAX_TOOL_CALLS is ever raised enough to cross
    LangGraph's recursion ceiling, this test starts raising
    GraphRecursionError instead of reaching the assertions below, which is
    exactly the regression it exists to catch.

    12 distinct proposals are queued — comfortably more than the budget of
    5 — so if the budget were ever silently removed, this test would either
    hang against the queue (consuming all 12) or terminate via LangGraph's
    recursion limit instead of an ESCALATE, not via the exact counts pinned
    below.
    """
    deps = build_deps(tmp_path, [
        _intents(order_status=0.9),
        RELEVANT,
        *[_tool_call("search_ticket_history", query=f"prior issue {i}") for i in range(12)],
    ])
    state = run(deps, "where is my order?")

    tool_events = [e for e in deps.tracer.events() if e["node"] == "act"]
    gate_events = [e for e in deps.tracer.events() if e["node"] == "gate"]
    # 4 loops ALLOW and run the tool; the 5th proposal reaches the gate only
    # after decide's own record_loop() has already pushed the loop count to
    # 5, so the gate itself sees loop_exhausted and ESCALATEs instead of the
    # 5th tool call ever running.
    assert len(tool_events) == 4
    assert [e["verdict"] for e in gate_events] == ["ALLOW", "ALLOW", "ALLOW", "ALLOW", "ESCALATE"]
    assert gate_events[-1]["rule_id"] == "budget"
    assert "budget exhausted" in state["answer"]
    # Only 7 of the 12 queued tool-call responses were ever consumed
    # (classify + relevance + 5 decide calls) — proof this terminated on
    # the harness's own budget, not by exhausting the fake queue.
    assert len(deps.llm.calls) == 7


def test_conversation_remembers_the_earlier_turn(tmp_path):
    """Turn two's question ("can I return it?") only makes sense answered in
    the context of turn one's order lookup. This proves `messages` genuinely
    accumulates via operator.add across separate `graph.invoke` calls on the
    same thread — a node (or a checkpoint restore) that returned the full
    message list instead of just the new items would still let turn two
    answer correctly by coincidence, so the load-bearing assertion is the
    second one below: turn one's own user message must still be present."""
    deps = build_deps(tmp_path, [
        _intents(order_status=0.9),
        RELEVANT,
        _tool_call("lookup_order", order_id="ORD-9001"),
        _answer("It is delayed."),
        _intents(refund_request=0.8),
        RELEVANT,
        _answer("Yes, 30 days from delivery."),
    ])
    graph = build_graph(deps)
    graph.invoke({"messages": [{"role": "user", "content": "where is my order?"}]}, CONFIG)
    deps.budget.start_turn()
    second = graph.invoke({"messages": [{"role": "user", "content": "can I return it?"}]}, CONFIG)

    assert "30 days" in second["answer"]
    contents = [m["content"] for m in second["messages"] if m["role"] == "user"]
    assert any("where is my order" in c for c in contents), "turn 1 was lost"
    assert any("can I return it" in c for c in contents)

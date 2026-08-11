"""Unit tests for agent/gradio_app.py's non-Gradio logic (run_turn,
render_trace) plus one smoke test for the Blocks layout.

Mirrors tests/test_graph_flow.py's FakeLLM queue pattern exactly, including
its documented call counts per node: classify always calls once; retrieve
calls once more for its relevance check whenever it doesn't take the
"no in-scope intent" shortcut; decide calls once per loop iteration.
"""
import json

from llm_gateway import LLMResponse, ToolCall

from agent.gradio_app import render_trace, run_turn
from agent.harness.graph import build_graph
from agent.observability.trace import TraceEvent
from tests.test_nodes import build_deps

CONFIG = {"configurable": {"thread_id": "TKT-1"}}

RELEVANT = LLMResponse(text="RELEVANT", tool_calls=[])


def _intents(**scores):
    return LLMResponse(text=json.dumps(scores), tool_calls=[])


def _tool_call(name, **args):
    return LLMResponse(text="", tool_calls=[ToolCall(name=name, arguments=args)])


def _answer(text):
    return LLMResponse(text=text, tool_calls=[])


def test_run_turn_returns_denied_then_allowed_trace_events(tmp_path):
    """Same scenario as test_graph_flow.py::test_denied_call_is_recovered_from,
    driven through run_turn instead of a bare graph.invoke: a cross-customer
    lookup is denied, the model retries with its own order, and the returned
    trace slice must show both verdicts and the grounded answer."""
    deps = build_deps(tmp_path, [
        _intents(delivery_issue=0.8),
        RELEVANT,
        _tool_call("lookup_order", order_id="ORD-7777"),
        _tool_call("lookup_order", order_id="ORD-9001"),
        _answer("Your order is delayed, arriving 2026-08-05."),
    ])
    graph = build_graph(deps)

    answer, events = run_turn(graph, CONFIG, deps, "where is my order?")

    assert "2026-08-05" in answer
    verdicts = [e["verdict"] for e in events if e["node"] == "gate"]
    assert verdicts == ["DENY", "ALLOW"]


def test_run_turn_only_returns_events_from_this_turn(tmp_path):
    """The `before` slice matters: run_turn must not return events emitted by
    a prior turn. Proven by running a first (throwaway) turn directly against
    deps.tracer, then checking run_turn's own turn doesn't include it."""
    deps = build_deps(tmp_path, [
        _intents(refund_request=0.9),
        RELEVANT,
        _answer("first turn answer"),
        _intents(refund_request=0.9),
        RELEVANT,
        _answer("You have 30 days from delivery."),
    ])
    graph = build_graph(deps)

    first_answer, first_events = run_turn(graph, CONFIG, deps, "how long for a refund?")
    second_answer, second_events = run_turn(graph, CONFIG, deps, "how long for a refund?")

    assert "30 days" in second_answer
    # If run_turn re-returned every event ever recorded instead of slicing
    # from `before`, second_events would be longer than first_events (it
    # would contain the first turn's respond event too); pin the exact
    # count instead of just "grew", so a broken slice that happens to
    # produce the same length by coincidence still gets caught.
    assert len(second_events) == len(first_events)
    respond_docs = [e["doc_id"] for e in second_events if e["node"] == "respond"]
    assert len(respond_docs) == 1
    assert "refund-eligibility" in respond_docs[0]


def test_run_turn_reports_an_abstained_turn(tmp_path):
    deps = build_deps(tmp_path, [
        _intents(out_of_scope=0.9),
        _answer("My knowledge base does not cover customs fees."),
    ])
    graph = build_graph(deps)

    answer, events = run_turn(graph, CONFIG, deps, "who pays customs duties?")

    assert "does not cover" in answer
    retrieve_events = [e for e in events if e["node"] == "retrieve"]
    assert retrieve_events
    assert retrieve_events[0]["reason"] == "no_in_scope_intent"
    # No gate/act events at all on the abstain path -- nothing to look up.
    assert not [e for e in events if e["node"] == "gate"]


def test_run_turn_catches_a_graph_failure_without_losing_partial_trace(tmp_path, monkeypatch):
    """If graph.invoke blows up mid-turn, run_turn must return the plain
    fallback string rather than propagating, and must still return whatever
    trace events were emitted before the failure -- not an empty list."""
    deps = build_deps(tmp_path, [_intents(refund_request=0.9)])
    graph = build_graph(deps)

    real_invoke = graph.invoke

    def _boom(*args, **kwargs):
        # Emit one real trace event ourselves before raising, exactly like a
        # mid-turn crash would leave behind (a partial record, not nothing).
        deps.tracer.emit(TraceEvent(deps.session.ticket_id, "classify",
                                    intents=[("refund_request", 0.9)]))
        raise RuntimeError("boom")

    monkeypatch.setattr(graph, "invoke", _boom)

    answer, events = run_turn(graph, CONFIG, deps, "anything")

    assert answer == "Something went wrong processing that request."
    assert len(events) == 1
    assert events[0]["node"] == "classify"


def test_run_turn_multi_turn_conversation_uses_earlier_turns_tool_result(tmp_path):
    """Mirrors test_graph_flow.py::test_conversation_remembers_the_earlier_turn:
    turn two's answer only makes sense if turn one's lookup_order result is
    still in context. Two separate run_turn calls on the same graph/config/
    deps, exactly as the UI would drive it turn by turn.

    The canned "30 days" answer string proves nothing on its own -- FakeLLM
    is a blind FIFO pop, so it would return that same string on turn 2 even
    with zero cross-turn memory. The load-bearing assertion is on
    deps.llm.calls, and it must be scoped to turn 2's own calls specifically
    -- checking the whole accumulated call history is not enough, since
    turn 1's own classify/decide calls already contain turn 1's question
    regardless of whether the graph carried anything across turns at all.
    Slicing from `calls_before_second` isolates the calls made *during*
    turn 2, so finding turn 1's content there can only mean the graph's
    checkpointed state (same thread_id) actually fed it back in -- exactly
    the property being named."""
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

    first_answer, _ = run_turn(graph, CONFIG, deps, "where is my order?")
    calls_before_second = len(deps.llm.calls)
    second_answer, _ = run_turn(graph, CONFIG, deps, "can I return it?")

    assert "delayed" in first_answer
    assert "30 days" in second_answer
    second_turn_calls = deps.llm.calls[calls_before_second:]
    contents = [m["content"] for call in second_turn_calls for m in call["messages"]
                if m["role"] == "user"]
    assert any("where is my order" in c for c in contents), "turn 1's question was lost"
    assert any("can I return it" in c for c in contents)


def test_render_trace_on_empty_events_says_so():
    assert "no trace events" in render_trace([])


def test_render_trace_includes_verdict_and_rule_id():
    events = [{"node": "gate", "tool": "lookup_order", "verdict": "DENY",
               "rule_id": "ownership", "reason": "not accessible to CUST-01"}]
    text = render_trace(events)
    assert "gate" in text
    assert "DENY" in text
    assert "ownership" in text


def test_render_trace_includes_doc_id_for_retrieve_and_respond():
    events = [
        {"node": "retrieve", "retriever": "hybrid", "doc_id": ["shipping-delays"],
         "scores": [0.71], "abstained": False, "needs_llm_check": True},
        {"node": "respond", "doc_id": ["shipping-delays"]},
    ]
    text = render_trace(events)
    assert "shipping-delays" in text
    assert "hybrid" in text
    # Both lines carry the doc id; distinguishing them isn't the point here
    # (that would be brittle), just that the id itself is visible twice.
    assert text.count("shipping-delays") == 2


def test_render_trace_includes_intents_with_scores():
    events = [{"node": "classify", "intents": [["order_status", 0.9], ["refund_request", 0.2]]}]
    text = render_trace(events)
    assert "order_status" in text
    assert "0.9" in text


def test_render_trace_is_missing_a_field_that_is_not_present():
    """A mutation check for render_trace itself: a field absent from the
    event dict must not silently appear in the rendered text (e.g. a
    hard-coded label leaking in regardless of input)."""
    events = [{"node": "escalate", "reason": "budget exhausted"}]
    text = render_trace(events)
    assert "budget exhausted" in text
    assert "DENY" not in text
    assert "ownership" not in text


def test_build_ui_smoke(tmp_path):
    """The only place Gradio is imported in the test suite. Constructs the
    Blocks layout against a real (FakeLLM-backed) graph/deps and asserts it
    doesn't raise -- no .launch(), no server."""
    import gradio as gr

    from agent.gradio_app import build_ui

    deps = build_deps(tmp_path, [])
    graph = build_graph(deps)
    demo = build_ui(graph, CONFIG, deps)
    assert isinstance(demo, gr.Blocks)

import json
from dataclasses import replace

from agent.data.stores import JsonAccountStore, JsonOrderStore
from agent.harness.budget import Budget
from agent.harness.nodes import (act, classify, decide, deny_feedback, escalate,
                                 gate_node, respond, retrieve,
                                 route_after_decide, route_after_gate)
from agent.harness.ownership import build_manifest
from agent.harness.session import SessionContext
from agent.harness.state import Deps
from agent.knowledge.retriever import build_retriever
from llm_gateway import LLMResponse, ToolCall
from tests.fake_llm import FakeLLM
from agent.memory.history import JsonTicketHistoryStore
from agent.observability.trace import Tracer
from agent.tools.client import ToolClient

SESSION = SessionContext("SES-1", "CUST-01", "TKT-1", "cli", "normal")


def build_deps(tmp_path, responses):
    orders = JsonOrderStore("agent/data/fixtures/orders.json")
    budget = Budget()
    budget.start_turn()
    return Deps(
        session=SESSION,
        budget=budget,
        llm=FakeLLM(responses),
        retriever=build_retriever("bm25", "agent/knowledge/corpus"),
        orders=orders,
        accounts=JsonAccountStore("agent/data/fixtures/accounts.json"),
        history=JsonTicketHistoryStore("agent/data/fixtures/tickets.json"),
        manifest=build_manifest(orders),
        tools=ToolClient(SESSION),
        tracer=Tracer(str(tmp_path / "trace.jsonl"), echo=False),
    )


def test_classify_parses_multi_label_confidences(tmp_path):
    deps = build_deps(tmp_path, [LLMResponse(
        text=json.dumps({"delivery_issue": 0.8, "refund_request": 0.6}), tool_calls=[])])
    state = classify({"messages": [{"role": "user", "content": "late and I want a refund"}]}, deps)
    assert dict(state["intents"])["delivery_issue"] == 0.8
    assert dict(state["intents"])["refund_request"] == 0.6


def test_classify_injects_the_history_header(tmp_path):
    deps = build_deps(tmp_path, [LLMResponse(text='{"order_status": 0.9}', tool_calls=[])])
    state = classify({"messages": [{"role": "user", "content": "where is my order"}]}, deps)
    assert "CUST-01" in state["history_header"]
    assert "2 prior tickets" in state["history_header"]


def test_classify_falls_back_to_out_of_scope_on_bad_json(tmp_path):
    deps = build_deps(tmp_path, [LLMResponse(text="not json at all", tool_calls=[])])
    state = classify({"messages": [{"role": "user", "content": "???"}]}, deps)
    assert dict(state["intents"])["out_of_scope"] == 1.0


def test_retrieve_returns_chunks_for_a_covered_question(tmp_path):
    deps = build_deps(tmp_path, [])
    state = retrieve({
        "messages": [{"role": "user", "content": "how long do I have to get a refund?"}],
        "intents": [("refund_request", 0.9)],
    }, deps)
    assert not state["abstained"]
    assert state["chunks"][0]["doc_id"] == "refund-eligibility"
    # Pins that the relevance check actually ran (needs_llm_check is true for
    # every non-abstained result) rather than merely happening not to matter
    # for this question — without this, a `retrieve` that never called the
    # LLM at all would still pass every other assertion in this test.
    assert len(deps.llm.calls) == 1


def test_retrieve_abstains_on_an_uncovered_question(tmp_path):
    """`out_of_scope` is the only intent that clears the floor here, so
    `retrieve` abstains before spending a retriever or LLM call on a ticket
    that was already classified as having no in-scope topic at all."""
    deps = build_deps(tmp_path, [])
    state = retrieve({
        "messages": [{"role": "user", "content": "who pays international customs duties?"}],
        "intents": [("out_of_scope", 0.9)],
    }, deps)
    assert state["abstained"]
    assert state["chunks"] == []
    assert deps.llm.calls == []


def test_retrieve_abstains_when_the_relevance_check_rejects_the_chunk(tmp_path):
    """Exercises the branch the previous test no longer can: a question that
    clears the retriever's floor but is judged IRRELEVANT by the LLM check.
    This is the path property 2 (task-12 brief) actually depends on."""
    deps = build_deps(tmp_path, [LLMResponse(text="IRRELEVANT", tool_calls=[])])
    state = retrieve({
        "messages": [{"role": "user", "content": "how long do I have to get a refund?"}],
        "intents": [("refund_request", 0.9)],
    }, deps)
    assert state["abstained"]
    assert state["chunks"] == []
    assert len(deps.llm.calls) == 1


def test_gate_node_writes_a_decision_into_state(tmp_path):
    """The gate is a node, not an edge function — so the verdict is visible to
    the trace instead of vanishing into a routing string."""
    deps = build_deps(tmp_path, [])
    state = gate_node({"proposal": {"tool": "lookup_order", "args": {"order_id": "ORD-7777"}}}, deps)
    assert state["gate_decision"]["verdict"] == "DENY"
    assert state["gate_decision"]["rule_id"] == "ownership"


def test_gate_node_traces_every_verdict(tmp_path):
    deps = build_deps(tmp_path, [])
    gate_node({"proposal": {"tool": "lookup_order", "args": {"order_id": "ORD-9001"}}}, deps)
    nodes = [e["node"] for e in deps.tracer.events()]
    assert "gate" in nodes


def test_act_runs_the_tool_and_records_the_call(tmp_path):
    # `act` reads the gate's validated snapshot from `gate_decision.proposal`,
    # never the raw `state["proposal"]` the caller supplied to `decide` —
    # that is the fix that closes the time-of-check/time-of-use gap the gate
    # went through five review rounds over. A state shaped like an earlier
    # draft of this test (a bare top-level "proposal" key, no gate_decision)
    # would KeyError against the current `act`, which is exactly the point:
    # it proves `act` is not falling back to the unvalidated key.
    deps = build_deps(tmp_path, [])
    state = act({"gate_decision": {"proposal": {"tool": "lookup_order",
                                                "args": {"order_id": "ORD-9001"}}},
                 "tool_results": []}, deps)
    assert state["tool_results"][0]["result"]["status"] == "delayed"


def test_route_after_gate_maps_verdict_to_destination():
    assert route_after_gate({"gate_decision": {"verdict": "ALLOW"}}) == "act"
    # DENY routes through deny_feedback, which puts the refusal into context
    # before re-entering decide, so the model can correct rather than retry.
    assert route_after_gate({"gate_decision": {"verdict": "DENY"}}) == "deny_feedback"
    assert route_after_gate({"gate_decision": {"verdict": "ESCALATE"}}) == "escalate"


def test_deny_feedback_adds_the_refusal_to_context(tmp_path):
    deps = build_deps(tmp_path, [])
    state = deny_feedback({"gate_decision": {"verdict": "DENY", "rule_id": "ownership",
                                             "reason": "not accessible to CUST-01"}}, deps)
    assert "refused" in state["messages"][0]["content"]
    assert state["proposal"] is None


def test_route_after_decide_sends_a_tool_call_to_the_gate():
    assert route_after_decide({"proposal": {"tool": "lookup_order", "args": {}}}) == "gate"


def test_route_after_decide_sends_an_answer_to_respond():
    assert route_after_decide({"proposal": None, "answer": "here you go"}) == "respond"


def test_decide_escalates_when_the_loop_budget_is_gone(tmp_path):
    deps = build_deps(tmp_path, [])
    for _ in range(5):
        deps.budget.record_loop()
    state = decide({"messages": [{"role": "user", "content": "hi"}],
                    "chunks": [], "abstained": False, "history_header": "", "tool_results": []}, deps)
    assert state["proposal"] is None
    assert state["escalation_reason"]


def test_decide_proposes_a_tool_call_from_the_llm(tmp_path):
    """The one path connecting `decide` to the gate: an LLM response carrying
    a tool call must become a plain {"tool", "args"} proposal. This exercises
    reading `response.tool_calls[0]` by attribute — `llm_gateway.ToolCall` is
    a plain dataclass, not a 2-tuple, so `tool, args = response.tool_calls[0]`
    would raise TypeError here if `decide` tried to unpack it directly."""
    deps = build_deps(tmp_path, [LLMResponse(
        text="", tool_calls=[ToolCall(name="lookup_order", arguments={"order_id": "ORD-9001"})])])
    state = decide({"messages": [{"role": "user", "content": "where is my order"}],
                    "chunks": [], "abstained": False, "history_header": "", "tool_results": []}, deps)
    assert state["proposal"] == {"tool": "lookup_order", "args": {"order_id": "ORD-9001"}}


def test_decide_escalates_on_a_repeated_proposal(tmp_path):
    """The tool-call budget dedups by (tool, args) within a turn; a model
    that keeps proposing the exact same call must be escalated, not looped
    forever."""
    call = ToolCall(name="lookup_order", arguments={"order_id": "ORD-9001"})
    deps = build_deps(tmp_path, [
        LLMResponse(text="", tool_calls=[call]),
        LLMResponse(text="", tool_calls=[call]),
    ])
    base_state = {"messages": [{"role": "user", "content": "where is my order"}],
                  "chunks": [], "abstained": False, "history_header": "", "tool_results": []}
    first = decide(base_state, deps)
    assert first["proposal"] == {"tool": "lookup_order", "args": {"order_id": "ORD-9001"}}
    second = decide(base_state, deps)
    assert second["proposal"] is None
    assert "repeated proposal" in second["escalation_reason"]


def test_decide_escalates_a_high_risk_intent_on_an_elevated_session(tmp_path):
    """A high-risk intent (refund_request) on an elevated-risk account must
    be escalated to a human before decide ever calls the LLM."""
    deps = build_deps(tmp_path, [])
    elevated = replace(deps, session=SessionContext("SES-2", "CUST-02", "TKT-2", "cli", "elevated"))
    state = decide({"messages": [{"role": "user", "content": "I want a refund"}],
                    "intents": [("refund_request", 0.9)],
                    "chunks": [], "abstained": False, "history_header": "", "tool_results": []},
                   elevated)
    assert state["proposal"] is None
    assert "refund_request" in state["escalation_reason"]
    # And it must not have spent an LLM call getting there.
    assert elevated.llm.calls == []


def test_respond_records_the_grounding_docs(tmp_path):
    deps = build_deps(tmp_path, [])
    respond({"answer": "Refunds take 30 days.",
             "chunks": [{"doc_id": "refund-eligibility", "text": "...", "score": 4.2}]}, deps)
    grounded = [e for e in deps.tracer.events() if e["node"] == "respond"]
    assert grounded[0]["doc_id"] == ["refund-eligibility"]


def test_escalate_records_a_reason(tmp_path):
    deps = build_deps(tmp_path, [])
    state = escalate({"escalation_reason": "budget exhausted"}, deps)
    assert "budget exhausted" in state["answer"]

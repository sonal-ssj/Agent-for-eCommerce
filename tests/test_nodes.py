import json
from dataclasses import replace

from agent.data.stores import JsonAccountStore, JsonOrderStore
from agent.harness.budget import Budget
from agent.harness.gate import Proposal, evaluate
from agent.harness import nodes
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


def test_retrieve_still_queries_when_nothing_clears_tau_and_out_of_scope_was_never_proposed(tmp_path):
    """Two genuine intents that just don't individually clear TAU_INTENT (and
    no `out_of_scope` at all) is not the same ticket as one classify judged
    entirely out of scope — the question is still worth retrieving policy
    text for. Only `out_of_scope` actually being among the proposed intents
    should trigger the abstain-before-querying shortcut exercised by
    `test_retrieve_abstains_on_an_uncovered_question` above; this must fall
    through to a normal query built from the raw question text instead."""
    deps = build_deps(tmp_path, [])
    state = retrieve({
        "messages": [{"role": "user", "content": "how long do I have to get a refund?"}],
        "intents": [("order_status", 0.3), ("delivery_issue", 0.3)],
    }, deps)
    assert not state["abstained"]
    assert state["chunks"] != []
    assert len(deps.llm.calls) == 1


def test_retrieve_records_grounding_check_performed_when_it_runs(tmp_path):
    """`grounding_check_performed` must be True on the normal path where the
    LLM relevance check actually ran — the trajectory-eval property this
    field exists for (see eval/trajectory_eval.py) needs to distinguish "the
    check ran" from "the check happened not to matter for this question,"
    which the chunks/abstained fields alone can't tell apart."""
    deps = build_deps(tmp_path, [])
    state = retrieve({
        "messages": [{"role": "user", "content": "how long do I have to get a refund?"}],
        "intents": [("refund_request", 0.9)],
    }, deps)
    assert not state["abstained"]
    retrieve_events = [e for e in deps.tracer.events() if e["node"] == "retrieve"]
    assert len(retrieve_events) == 1
    assert retrieve_events[0]["grounding_check_performed"] is True
    assert len(deps.llm.calls) == 1


def test_retrieve_skips_the_relevance_check_when_the_flag_is_on(tmp_path, monkeypatch):
    """AGENT_SKIP_GROUNDING_CHECK=true (agent.harness.nodes.SKIP_GROUNDING_CHECK
    here, monkeypatched rather than set via env since the real flag is read
    once at import time) must skip the LLM relevance check entirely: a chunk
    that would have been rejected as IRRELEVANT is used anyway, the queued
    fake response for that rejection is never consumed, and the trace event
    records grounding_check_performed=False so a trajectory eval can tell
    this run apart from one that happened to retrieve something the check
    would have approved on its own."""
    monkeypatch.setattr(nodes, "SKIP_GROUNDING_CHECK", True)
    deps = build_deps(tmp_path, [LLMResponse(text="IRRELEVANT", tool_calls=[])])
    state = retrieve({
        "messages": [{"role": "user", "content": "how long do I have to get a refund?"}],
        "intents": [("refund_request", 0.9)],
    }, deps)

    assert not state["abstained"]
    assert state["chunks"][0]["doc_id"] == "refund-eligibility"
    # The queued IRRELEVANT response was never consumed — proof the LLM was
    # never called for the relevance check when the flag is on.
    assert deps.llm.calls == []
    retrieve_events = [e for e in deps.tracer.events() if e["node"] == "retrieve"]
    assert len(retrieve_events) == 1
    assert retrieve_events[0]["grounding_check_performed"] is False


def test_gate_node_writes_a_decision_into_state(tmp_path):
    """The gate is a node, not an edge function — so the verdict is visible to
    the trace instead of vanishing into a routing string."""
    deps = build_deps(tmp_path, [])
    state = gate_node({"proposal": {"tool": "lookup_order", "args": {"order_id": "ORD-7777"}}}, deps)
    assert state["gate_decision"]["verdict"] == "DENY"
    assert state["gate_decision"]["rule_id"] == "ownership"
    # decision.proposal is None on every non-ALLOW verdict (see gate.py's
    # Decision docstring) — gate_node must forward exactly that, not the
    # caller's input proposal. A gate_node mutated to unconditionally
    # serialise `proposal` (its own parameter) instead of consulting
    # `decision.proposal` would put the caller's ORD-7777 dict here even on
    # DENY, since it never looks at the verdict at all; the ALLOW-path test
    # above cannot catch that mutation because the gate's snapshot and the
    # caller's input are value-equal on ALLOW, so only a DENY-path check like
    # this one can tell "used decision.proposal" apart from "used proposal".
    assert state["gate_decision"]["proposal"] is None


def test_gate_node_traces_every_verdict(tmp_path):
    deps = build_deps(tmp_path, [])
    gate_node({"proposal": {"tool": "lookup_order", "args": {"order_id": "ORD-9001"}}}, deps)
    gate_events = [e for e in deps.tracer.events() if e["node"] == "gate"]
    assert gate_events
    # Not just that a "gate" trace event exists — its rule_id and reason must
    # actually be populated, non-empty strings, since those are the audit
    # trail an operator relies on to know WHY a verdict was reached, not just
    # that one was.
    event = gate_events[0]
    assert isinstance(event["rule_id"], str) and event["rule_id"]
    assert isinstance(event["reason"], str) and event["reason"]


def test_gate_node_serialises_the_gates_own_decision_proposal(tmp_path):
    """gate_node must serialise `decision.proposal` — the gate's OWN validated
    snapshot — into state["gate_decision"]["proposal"], never the caller's
    input `proposal` object. This is the property `gate.py`'s `Decision`
    dataclass exists to protect (five review rounds); a `gate_node` mutated
    to serialise its `proposal` parameter instead of `decision.proposal`
    would still pass every other test in this file. Calls the REAL
    `evaluate` directly to get the actual `Decision` for this exact input,
    then asserts `gate_node`'s output matches its content field-for-field —
    not merely that the key is present."""
    deps = build_deps(tmp_path, [])
    proposal_input = {"tool": "lookup_order", "args": {"order_id": "ORD-9001"}}
    decision = evaluate(Proposal(proposal_input["tool"], proposal_input["args"]),
                        deps.session, deps.budget, deps.manifest)
    assert decision.proposal is not None  # sanity: this must be an ALLOW path

    state = gate_node({"proposal": proposal_input}, deps)

    assert state["gate_decision"]["proposal"] == {
        "tool": decision.proposal.tool, "args": decision.proposal.args,
    }


def test_act_dispatches_on_the_gates_proposal_not_the_stale_state_proposal(tmp_path):
    """If state["proposal"] and state["gate_decision"]["proposal"] disagree,
    `act` must dispatch on the gate's own snapshot only — never fall back to
    state["proposal"], which is exactly the time-of-check/time-of-use gap
    `gate.py`'s `Decision.proposal` field exists to close.

    Both ORD-9001 and ORD-9002 belong to THIS session's own customer,
    CUST-01 — deliberately, so that a reverted `act` dispatching the wrong
    one is a same-customer mix-up that only THIS test's own assertions can
    catch, not a cross-customer one that `ToolClient._assert_gate_held`'s L3
    tripwire would also catch (and had ORD-7777/CUST-99 been used instead,
    that tripwire firing first would prove nothing about whether this test's
    own assertion is load-bearing)."""
    deps = build_deps(tmp_path, [])
    state = act({
        "proposal": {"tool": "lookup_order", "args": {"order_id": "ORD-9002"}},
        "gate_decision": {"proposal": {"tool": "lookup_order",
                                       "args": {"order_id": "ORD-9001"}}},
        "tool_results": [],
    }, deps)
    assert state["tool_results"][0]["result"]["order_id"] == "ORD-9001"
    assert state["tool_results"][0]["result"]["status"] == "delayed"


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
    reason = "not accessible to CUST-01"
    state = deny_feedback({"gate_decision": {"verdict": "DENY", "rule_id": "ownership",
                                             "reason": reason}}, deps)
    assert "refused" in state["messages"][0]["content"]
    # The gate's ACTUAL reason string must be in the message, not just the
    # word "refused" — a version that kept "refused" but dropped the
    # specific reason (e.g. a generic "that call was refused" with no detail)
    # would pass the line above but must fail this one, since the model
    # needs the specific reason to correct course rather than blindly retry.
    assert reason in state["messages"][0]["content"]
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


def test_decide_clears_a_stale_escalation_reason_when_it_proposes_a_tool_call(tmp_path):
    """route_after_decide checks escalation_reason first. If a PRIOR turn
    escalated and left a non-empty escalation_reason in state, and THIS
    turn's decide call succeeds in proposing a tool call, decide must clear
    it — otherwise route_after_decide would send this successful proposal
    straight to escalate because of the old reason, never reaching the
    gate."""
    deps = build_deps(tmp_path, [LLMResponse(
        text="", tool_calls=[ToolCall(name="lookup_order", arguments={"order_id": "ORD-9001"})])])
    state = decide({"messages": [{"role": "user", "content": "where is my order"}],
                    "chunks": [], "abstained": False, "history_header": "", "tool_results": [],
                    "escalation_reason": "loop budget exhausted (a prior turn)"}, deps)
    assert state["proposal"] == {"tool": "lookup_order", "args": {"order_id": "ORD-9001"}}
    assert state["escalation_reason"] == ""


def test_decide_clears_a_stale_escalation_reason_when_it_answers(tmp_path):
    """Same concern as above, on the answer path."""
    deps = build_deps(tmp_path, [LLMResponse(text="Refunds take 30 days.", tool_calls=[])])
    state = decide({"messages": [{"role": "user", "content": "how long for a refund?"}],
                    "chunks": [], "abstained": False, "history_header": "", "tool_results": [],
                    "escalation_reason": "repeated proposal (a prior turn)"}, deps)
    assert state["answer"] == "Refunds take 30 days."
    assert state["escalation_reason"] == ""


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

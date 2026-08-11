import json
import os

from agent.harness import prompts
from agent.harness.gate import Proposal, evaluate
from agent.harness.state import HIGH_RISK_INTENTS, TAU_INTENT, AgentState, Deps
from agent.observability.trace import TraceEvent
from agent.tools.server import MODEL_TOOL_SCHEMAS

# Regression toggle for Assignment 2's trajectory eval (see
# eval/trajectory_eval.py and docs/superpowers/specs/2026-08-11-assignment-2-
# phase1-design.md). Read once at import time, defaulting to `false` — today's
# correct behavior. When `true`, `retrieve` skips the LLM relevance check
# entirely: any chunk the retriever returns is used regardless of fit, since
# Assignment 1's Task 6 found BM25's abstention floor is 0.0 and can never
# abstain on its own — the LLM check is the only thing actually judging
# groundedness.
SKIP_GROUNDING_CHECK = os.environ.get("AGENT_SKIP_GROUNDING_CHECK", "false").lower() == "true"


def _last_user_message(state: AgentState) -> str:
    for message in reversed(state.get("messages", [])):
        if message["role"] == "user":
            return message["content"]
    return ""


def classify(state: AgentState, deps: Deps) -> AgentState:
    question = _last_user_message(state)
    header = state.get("history_header") or deps.history.header_for(deps.session.customer_id)

    response = deps.llm(
        messages=[{"role": "system", "content": prompts.CLASSIFY},
                  {"role": "user", "content": question}],
    )
    try:
        raw = json.loads(response.text)
        intents = [(label, float(score)) for label, score in raw.items()]
    except (json.JSONDecodeError, ValueError, AttributeError):
        intents = [("out_of_scope", 1.0)]

    intents.sort(key=lambda pair: pair[1], reverse=True)
    deps.tracer.emit(TraceEvent(deps.session.ticket_id, "classify", intents=intents))
    return {"intents": intents, "history_header": header}


def retrieve(state: AgentState, deps: Deps) -> AgentState:
    """Builds the retrieval query from every intent that clears TAU_INTENT,
    then always runs the LLM relevance check on whatever survives the
    retriever's garbage floor (no grey band — Task 6 removed it, so
    `needs_llm_check` is true for everything that isn't abstained)."""
    question = _last_user_message(state)
    intents = state.get("intents", [])

    # `out_of_scope` is a classification label, not searchable content — it
    # must never itself become a query term.
    live = [label for label, score in intents
            if score >= TAU_INTENT and label != "out_of_scope"]

    # Abstain-before-querying only when `out_of_scope` was actually among the
    # proposed intents AND nothing else cleared the floor — i.e. classify
    # judged this ticket to have no in-scope topic at all. A ticket with
    # genuine intents that just don't individually clear TAU_INTENT (e.g. two
    # intents at 0.3 each, no `out_of_scope` proposed) still has a real
    # question worth retrieving policy text for; it falls through to the
    # normal query below instead of losing its grounding silently.
    out_of_scope_proposed = any(label == "out_of_scope" for label, _ in intents)
    if not live and out_of_scope_proposed:
        deps.tracer.emit(TraceEvent(deps.session.ticket_id, "retrieve",
                                    retriever=deps.retriever.name,
                                    reason="no_in_scope_intent",
                                    grounding_check_performed=False))
        return {"chunks": [], "abstained": True}

    query = " ".join([question, *live])
    result = deps.retriever.retrieve(query)

    performed = False
    if result.needs_llm_check and result.chunks and not SKIP_GROUNDING_CHECK:
        performed = True
        verdict = deps.llm(
            messages=[
                {"role": "system", "content": prompts.RELEVANCE},
                {"role": "user",
                 "content": f"Question: {question}\n\nText: {result.chunks[0].text}"},
            ],
        )
        if "IRRELEVANT" in verdict.text.upper():
            deps.tracer.emit(TraceEvent(deps.session.ticket_id, "retrieve",
                                        retriever=deps.retriever.name,
                                        reason="llm_check_rejected",
                                        grounding_check_performed=performed))
            return {"chunks": [], "abstained": True}

    chunks = [
        {"doc_id": c.doc_id, "text": c.text, "score": round(c.score, 4)}
        for c in ([] if result.abstained else result.chunks)
    ]
    deps.tracer.emit(TraceEvent(
        deps.session.ticket_id, "retrieve", retriever=deps.retriever.name,
        doc_id=[c["doc_id"] for c in chunks], scores=[c["score"] for c in chunks],
        abstained=result.abstained, needs_llm_check=result.needs_llm_check,
        grounding_check_performed=performed,
    ))
    return {"chunks": chunks, "abstained": result.abstained}


def decide(state: AgentState, deps: Deps) -> AgentState:
    # The loop budget is PER-TURN: check it before doing any more work this
    # turn, rather than looping until something else notices.
    if deps.budget.loop_exhausted:
        return {"proposal": None, "escalation_reason": "loop budget exhausted"}

    high_risk = [label for label, score in state.get("intents", [])
                 if score >= TAU_INTENT and label in HIGH_RISK_INTENTS]
    if high_risk and deps.session.risk_tier == "elevated":
        return {"proposal": None,
                "escalation_reason": f"high-risk intent {high_risk} on an elevated-risk account"}

    deps.budget.record_loop()

    policy = "\n\n".join(f"[{c['doc_id']}]\n{c['text']}" for c in state.get("chunks", []))
    system = prompts.DECIDE.format(
        header=state.get("history_header", ""),
        policy=policy or "(nothing in the knowledge base covers this question)",
    )
    messages = list(state.get("messages", []))
    for record in state.get("tool_results", []):
        messages.append({"role": "user",
                         "content": f"Tool {record['tool']} returned: {json.dumps(record['result'])}"})

    response = deps.llm(
        messages=[{"role": "system", "content": system}, *messages],
        tools=MODEL_TOOL_SCHEMAS,
    )

    if response.is_answer:
        deps.tracer.emit(TraceEvent(deps.session.ticket_id, "decide", reason="answer"))
        # Clear any escalation_reason left over from a PRIOR turn that
        # escalated — route_after_decide checks escalation_reason first, so
        # a stale non-empty value here would send THIS turn's answer to
        # escalate regardless of what decide just returned.
        return {"proposal": None, "answer": response.text, "escalation_reason": ""}

    # `response.tool_calls[0]` is an `llm_gateway.ToolCall` — a plain
    # dataclass, not a 2-tuple — so it must be read by attribute, not
    # unpacked. (`tool, args = response.tool_calls[0]` raises TypeError; this
    # path had no coverage in the earlier draft, which is how that slipped
    # through.)
    call = response.tool_calls[0]
    tool, args = call.name, call.arguments
    if deps.budget.record_proposal(tool, args):
        deps.tracer.emit(TraceEvent(deps.session.ticket_id, "decide",
                                    reason="repeated_proposal", tool=tool, args=args))
        return {"proposal": None, "escalation_reason": f"repeated proposal {tool}{args}"}

    deps.tracer.emit(TraceEvent(deps.session.ticket_id, "decide", tool=tool, args=args))
    # Same stale-escalation_reason concern as the answer path above.
    return {"proposal": {"tool": tool, "args": args}, "escalation_reason": ""}


def gate_node(state: AgentState, deps: Deps) -> AgentState:
    """THE BOUNDARY as a node. A conditional edge returns a routing string and
    cannot write to state, which would make the verdict invisible to the trace."""
    proposal = state["proposal"]
    decision = evaluate(
        Proposal(proposal["tool"], proposal["args"]),
        deps.session, deps.budget, deps.manifest,
    )
    deps.tracer.emit(TraceEvent(
        deps.session.ticket_id, "gate", tool=proposal["tool"],
        verdict=decision.verdict.value, rule_id=decision.rule_id, reason=decision.reason,
    ))
    # Carry the gate's OWN validated snapshot, not the caller's object.
    # `act` must use this and never re-read state["proposal"] — that is what
    # closes the time-of-check/time-of-use gap end to end.
    return {"gate_decision": {
        "verdict": decision.verdict.value,
        "rule_id": decision.rule_id,
        "reason": decision.reason,
        "proposal": ({"tool": decision.proposal.tool, "args": decision.proposal.args}
                     if decision.proposal else None),
    }}


def act(state: AgentState, deps: Deps) -> AgentState:
    # The gate's validated snapshot — NOT state["proposal"], which the caller
    # may have mutated after the verdict was issued. This is the fix for the
    # time-of-check/time-of-use gap the gate went through five review rounds
    # to close: reading state["proposal"] here would reopen it silently.
    proposal = state["gate_decision"]["proposal"]
    deps.budget.record_tool_call()
    result = deps.tools.call(proposal["tool"], proposal["args"])
    deps.tracer.emit(TraceEvent(deps.session.ticket_id, "act",
                                tool=proposal["tool"], result=result))
    # tool_results accumulates via operator.add — return only the new record.
    return {"tool_results": [{"tool": proposal["tool"], "result": result}],
            "proposal": None}


def deny_feedback(state: AgentState, deps: Deps) -> AgentState:
    """A DENY re-enters `decide` with the refusal in context so the model can
    correct course rather than silently retrying."""
    decision = state["gate_decision"]
    # messages accumulates via operator.add — return only the new message.
    return {"messages": [{"role": "user",
                          "content": f"The harness refused that call: {decision['reason']}. "
                                     f"Do not retry it."}],
            "proposal": None}


def respond(state: AgentState, deps: Deps) -> AgentState:
    doc_ids = [c["doc_id"] for c in state.get("chunks", [])]
    deps.tracer.emit(TraceEvent(deps.session.ticket_id, "respond", doc_id=doc_ids))
    return {"answer": state.get("answer", "")}


def escalate(state: AgentState, deps: Deps) -> AgentState:
    reason = state.get("escalation_reason") or (
        state.get("gate_decision", {}) or {}).get("reason", "unspecified")
    deps.tracer.emit(TraceEvent(deps.session.ticket_id, "escalate", reason=reason))
    return {"answer": f"Handing this to a human colleague. Reason: {reason}"}


def route_after_decide(state: AgentState) -> str:
    if state.get("escalation_reason"):
        return "escalate"
    return "gate" if state.get("proposal") else "respond"


def route_after_gate(state: AgentState) -> str:
    return {"ALLOW": "act", "DENY": "deny_feedback",
            "ESCALATE": "escalate"}[state["gate_decision"]["verdict"]]

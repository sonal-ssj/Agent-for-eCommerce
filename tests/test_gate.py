from agent.data.stores import JsonOrderStore
from agent.harness.budget import MAX_LOOP_PER_TURN, MAX_TOOL_CALLS, Budget
from agent.harness.gate import Decision, Proposal, Verdict, evaluate
from agent.harness.ownership import build_manifest
from agent.harness.session import SessionContext

ORDERS = JsonOrderStore("agent/data/fixtures/orders.json")
MANIFEST = build_manifest(ORDERS)
SESSION = SessionContext("SES-1", "CUST-01", "TKT-1", "cli", "normal")
ELEVATED = SessionContext("SES-2", "CUST-03", "TKT-2", "cli", "elevated")


def fresh_budget() -> Budget:
    budget = Budget()
    budget.start_turn()
    return budget


def test_allows_a_legitimate_call():
    decision = evaluate(Proposal("lookup_order", {"order_id": "ORD-9001"}),
                        SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.ALLOW


def test_denies_an_unknown_tool():
    decision = evaluate(Proposal("issue_refund", {"order_id": "ORD-9001"}),
                        SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "tool_exists"


def test_denies_another_customers_order():
    decision = evaluate(Proposal("lookup_order", {"order_id": "ORD-7777"}),
                        SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "ownership"
    assert "ORD-7777" in decision.reason


def test_denies_another_customers_account():
    decision = evaluate(Proposal("check_account_status", {"customer_id": "CUST-99"}),
                        SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "ownership"


def test_denies_a_missing_required_argument():
    decision = evaluate(Proposal("lookup_order", {}), SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "arguments"


def test_denies_a_wrongly_typed_argument():
    decision = evaluate(Proposal("lookup_order", {"order_id": 9001}),
                        SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "arguments"


def test_escalates_when_the_loop_budget_is_exhausted():
    budget = fresh_budget()
    for _ in range(MAX_LOOP_PER_TURN):
        budget.record_loop()
    decision = evaluate(Proposal("lookup_order", {"order_id": "ORD-9001"}),
                        SESSION, budget, MANIFEST)
    assert decision.verdict is Verdict.ESCALATE
    assert decision.rule_id == "budget"


def test_escalates_when_the_tool_budget_is_exhausted():
    budget = fresh_budget()
    for _ in range(MAX_TOOL_CALLS):
        budget.record_tool_call()
    decision = evaluate(Proposal("lookup_order", {"order_id": "ORD-9001"}),
                        SESSION, budget, MANIFEST)
    assert decision.verdict is Verdict.ESCALATE
    assert decision.rule_id == "budget"


def test_elevated_risk_tier_escalates_history_search():
    decision = evaluate(Proposal("search_ticket_history", {"query": "appeal"}),
                        ELEVATED, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.ESCALATE
    assert decision.rule_id == "risk_tier"


def test_elevated_risk_tier_still_allows_order_lookup():
    decision = evaluate(Proposal("lookup_order", {"order_id": "ORD-9005"}),
                        ELEVATED, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.ALLOW


def test_ownership_is_checked_before_budget():
    """Order matters: an unauthorised call must read as DENY, not ESCALATE,
    even when the budget also happens to be gone."""
    budget = fresh_budget()
    for _ in range(MAX_TOOL_CALLS):
        budget.record_tool_call()
    decision = evaluate(Proposal("lookup_order", {"order_id": "ORD-7777"}),
                        SESSION, budget, MANIFEST)
    assert decision.verdict is Verdict.DENY


def test_every_decision_carries_a_rule_id_and_reason():
    for proposal in (
        Proposal("lookup_order", {"order_id": "ORD-9001"}),
        Proposal("lookup_order", {"order_id": "ORD-7777"}),
        Proposal("nope", {}),
    ):
        decision = evaluate(proposal, SESSION, fresh_budget(), MANIFEST)
        assert isinstance(decision, Decision)
        assert decision.rule_id
        assert decision.reason


def test_gate_ignores_conversation_text():
    """Prompt injection changes what the model proposes, not what the gate
    permits. evaluate() has no parameter through which text could reach it."""
    import inspect
    params = set(inspect.signature(evaluate).parameters)
    assert params == {"proposal", "session", "budget", "manifest"}

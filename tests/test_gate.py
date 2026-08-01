import pytest

from agent.data.stores import JsonOrderStore
from agent.harness.budget import MAX_LOOP_PER_TURN, MAX_TOOL_CALLS, Budget
from agent.harness.gate import TOOL_ARGS, Decision, Proposal, Verdict, evaluate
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


def test_denies_an_undeclared_extra_argument():
    decision = evaluate(
        Proposal("lookup_order", {"order_id": "ORD-9001", "unexpected": "x"}),
        SESSION, fresh_budget(), MANIFEST,
    )
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "arguments"


def test_search_ticket_history_with_injected_customer_id_is_denied():
    """CRITICAL: `Injected` means the model supplies no identifier - the gate
    must enforce that itself rather than trust that a downstream dispatcher
    will overwrite a model-proposed `customer_id`. If the dispatcher ever used
    `setdefault` instead of assignment, an undetected extra `customer_id`
    here would be a live cross-customer read."""
    decision = evaluate(
        Proposal("search_ticket_history", {"query": "late", "customer_id": "CUST-99"}),
        SESSION, fresh_budget(), MANIFEST,
    )
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "arguments"
    assert "customer_id" in decision.reason


def test_multiple_undeclared_keys_of_mixed_types_does_not_crash():
    """Regression: sorting undeclared keys with the default comparator
    raises TypeError as soon as two of them have incomparable types (e.g.
    one str key and one int key). Must still return a Decision, not raise."""
    decision = evaluate(
        Proposal("lookup_order", {"order_id": "ORD-9001", 1: "x", "z": "y"}),
        SESSION, fresh_budget(), MANIFEST,
    )
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "arguments"


def test_str_subclass_argument_value_is_denied():
    """CRITICAL: a str subclass with a forged __eq__ that always compares
    equal must not reach ALLOW. `isinstance(value, str)` is satisfied by any
    subclass; only exact type identity (`type(value) is str`) rejects it, at
    the gate's own argument-type check, before ownership ever runs."""

    class Evil(str):
        def __eq__(self, other):
            return True

        def __hash__(self):
            return super().__hash__()

    decision = evaluate(
        Proposal("check_account_status", {"customer_id": Evil("CUST-99")}),
        SESSION, fresh_budget(), MANIFEST,
    )
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "arguments"


def test_str_subclass_dict_key_is_denied():
    """The same forged-equality trick as a dict *key* (matching a declared
    key's hash and always comparing equal) must not slip an undeclared
    identifier past the key-set check. Rejecting any key whose type isn't
    exactly str closes this independently of the value-level fix above."""

    class EvilKey(str):
        def __eq__(self, other):
            return True

        def __hash__(self):
            return hash("customer_id")

    decision = evaluate(
        Proposal("search_ticket_history", {"query": "late", EvilKey("customer_id"): "CUST-99"}),
        SESSION, fresh_budget(), MANIFEST,
    )
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "arguments"


class BareSession:
    """Deliberately missing customer_id/risk_tier - simulates a caller that
    got session construction wrong, to prove evaluate() never raises."""


@pytest.mark.parametrize("proposal,session,budget,manifest", [
    pytest.param(
        Proposal("lookup_order", {"order_id": "ORD-9001"}), SESSION, fresh_budget(), None,
        id="manifest=None",
    ),
    pytest.param(
        Proposal(["lookup_order"], {"order_id": "ORD-9001"}), SESSION, fresh_budget(), MANIFEST,
        id="tool=non-string",
    ),
    pytest.param(
        Proposal("lookup_order", {"order_id": "ORD-9001"}), BareSession(), fresh_budget(), MANIFEST,
        id="session=missing-attributes",
    ),
    pytest.param(
        Proposal("lookup_order", {"order_id": "ORD-9001"}), SESSION, fresh_budget(), {"lookup_order": "oops"},
        id="manifest-entry=malformed",
    ),
    pytest.param(
        Proposal("lookup_order", {"order_id": "ORD-9001"}), SESSION, None, MANIFEST,
        id="budget=None",
    ),
])
def test_evaluate_never_raises_on_malformed_input(proposal, session, budget, manifest):
    """A permission boundary must never raise - a caller with a broad
    `except` would turn a crash into an unaccounted-for, unaudited path.
    Every one of these malformed inputs must come back as a Decision, and
    specifically as DENY, never an exception."""
    decision = evaluate(proposal, session, budget, manifest)
    assert isinstance(decision, Decision)
    assert decision.verdict is Verdict.DENY


def test_denies_when_args_is_none():
    decision = evaluate(Proposal("lookup_order", None), SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "arguments"


def test_denies_when_args_is_a_list():
    decision = evaluate(Proposal("lookup_order", []), SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "arguments"


def test_denies_a_tool_missing_from_the_manifest():
    """A tool present in TOOL_ARGS but absent from the manifest is a
    configuration error, not an ownership violation - the audit trail should
    say so."""
    broken_manifest = {k: v for k, v in MANIFEST.items() if k != "lookup_order"}
    decision = evaluate(Proposal("lookup_order", {"order_id": "ORD-9001"}),
                        SESSION, fresh_budget(), broken_manifest)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "manifest"


def test_tool_args_and_manifest_declare_the_same_tools():
    """Two sources of truth exist for which tools are known (TOOL_ARGS and
    the ownership manifest); nothing else notices if they drift apart."""
    assert set(TOOL_ARGS) == set(MANIFEST)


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


def test_unrecognised_risk_tier_is_treated_as_restricted():
    """Fail closed on the risk tier itself: only the exact string "normal" is
    unrestricted. A typo'd or unexpected tier value must not be waved through
    as if it were normal - that would be the same fail-open shape as trusting
    an absent manifest entry."""
    typo_tier = SessionContext("SES-3", "CUST-03", "TKT-3", "cli", "Elevated")
    decision = evaluate(Proposal("search_ticket_history", {"query": "appeal"}),
                        typo_tier, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.ESCALATE
    assert decision.rule_id == "risk_tier"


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
    permits. evaluate() has no parameter through which text could reach it,
    AND the module doesn't import a model client through which conversation
    text could reach it some other way (a closure, a module-level call,
    etc). The signature check alone would still pass a gate that imported
    anthropic/openai and called it inside the function body, so it is
    strengthened here with an AST check of gate.py's actual imports rather
    than a substring search of the source (which would false-positive on
    this file's own "no LLM" docstrings)."""
    import ast
    import inspect

    import agent.harness.gate as gate_module

    params = set(inspect.signature(evaluate).parameters)
    assert params == {"proposal", "session", "budget", "manifest"}

    tree = ast.parse(inspect.getsource(gate_module))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)

    banned_prefixes = ("anthropic", "openai")
    leaked = [name for name in imported
              if any(name.startswith(prefix) for prefix in banned_prefixes)]
    assert not leaked, f"gate.py must not import a model client, found: {leaked}"

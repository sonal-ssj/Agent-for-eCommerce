import dataclasses

import pytest

from agent.data.models import Account
from agent.data.stores import JsonAccountStore
from agent.harness.budget import MAX_LOOP_PER_TURN, MAX_TOOL_CALLS, Budget
from agent.harness.session import open_session

ACCOUNTS = JsonAccountStore("agent/data/fixtures/accounts.json")


class _StubAccountStore:
    """A minimal AccountStore that always returns one fixed account —
    used to exercise standing values that don't exist in the fixture file."""

    def __init__(self, account: Account) -> None:
        self._account = account

    def get(self, customer_id: str) -> Account | None:
        return self._account


def test_session_carries_the_authenticated_customer():
    session = open_session("CUST-01", "cli", ACCOUNTS)
    assert session.customer_id == "CUST-01"


def test_active_account_is_normal_risk():
    assert open_session("CUST-01", "cli", ACCOUNTS).risk_tier == "normal"


def test_suspended_account_is_elevated_risk():
    assert open_session("CUST-03", "cli", ACCOUNTS).risk_tier == "elevated"


def test_flagged_account_is_elevated_risk():
    assert open_session("CUST-02", "cli", ACCOUNTS).risk_tier == "elevated"


def test_unknown_customer_cannot_open_a_session():
    with pytest.raises(ValueError, match="unknown customer"):
        open_session("CUST-NOPE", "cli", ACCOUNTS)


def test_session_is_immutable():
    session = open_session("CUST-01", "cli", ACCOUNTS)
    with pytest.raises(dataclasses.FrozenInstanceError):
        session.customer_id = "CUST-99"


def test_unrecognised_standing_cannot_open_a_session():
    stub = _StubAccountStore(
        Account(
            customer_id="CUST-77",
            standing="closed",
            order_count=0,
            member_since="2020-01-01",
        )
    )
    with pytest.raises(ValueError, match="closed"):
        open_session("CUST-77", "cli", stub)


def test_loop_budget_exhausts():
    budget = Budget()
    budget.start_turn()
    for _ in range(MAX_LOOP_PER_TURN):
        assert not budget.loop_exhausted
        budget.record_loop()
    assert budget.loop_exhausted


def test_loop_budget_resets_each_turn():
    budget = Budget()
    budget.start_turn()
    for _ in range(MAX_LOOP_PER_TURN):
        budget.record_loop()
    assert budget.loop_exhausted
    budget.start_turn()
    assert not budget.loop_exhausted


def test_tool_budget_does_not_reset():
    budget = Budget()
    budget.start_turn()
    for _ in range(MAX_TOOL_CALLS):
        budget.record_tool_call()
    budget.start_turn()
    assert budget.tools_exhausted, "tool calls are per ticket, not per turn"


def test_repeated_proposal_is_detected():
    budget = Budget()
    budget.start_turn()
    assert not budget.record_proposal("lookup_order", {"order_id": "ORD-9001"})
    assert budget.record_proposal("lookup_order", {"order_id": "ORD-9001"})


def test_different_args_are_not_repeats():
    budget = Budget()
    budget.start_turn()
    budget.record_proposal("lookup_order", {"order_id": "ORD-9001"})
    assert not budget.record_proposal("lookup_order", {"order_id": "ORD-9002"})


def test_repeated_proposal_detected_regardless_of_key_order():
    budget = Budget()
    budget.start_turn()
    assert not budget.record_proposal("lookup_order", {"a": 1, "b": 2})
    assert budget.record_proposal("lookup_order", {"b": 2, "a": 1})


def test_proposal_with_non_serialisable_arg_does_not_crash():
    budget = Budget()
    budget.start_turn()
    assert not budget.record_proposal("lookup_order", {"tags": {1, 2, 3}})
    assert budget.record_proposal("lookup_order", {"tags": {1, 2, 3}})


def test_repeated_proposal_in_a_later_turn_is_not_flagged():
    budget = Budget()
    budget.start_turn()
    assert not budget.record_proposal("lookup_order", {"order_id": "ORD-9001"})
    budget.start_turn()
    assert not budget.record_proposal("lookup_order", {"order_id": "ORD-9001"})

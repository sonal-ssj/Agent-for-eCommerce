from agent.data.stores import JsonOrderStore
from agent.harness.gate import Proposal
from agent.harness.ownership import build_manifest, check_ownership
from agent.harness.session import SessionContext

ORDERS = JsonOrderStore("agent/data/fixtures/orders.json")
MANIFEST = build_manifest(ORDERS)
SESSION = SessionContext("SES-1", "CUST-01", "TKT-1", "cli", "normal")


def test_resolve_allows_an_owned_order():
    assert check_ownership(Proposal("lookup_order", {"order_id": "ORD-9001"}), SESSION, MANIFEST)


def test_resolve_rejects_another_customers_order():
    assert not check_ownership(Proposal("lookup_order", {"order_id": "ORD-7777"}), SESSION, MANIFEST)


def test_resolve_rejects_an_unknown_order():
    assert not check_ownership(Proposal("lookup_order", {"order_id": "ORD-0000"}), SESSION, MANIFEST)


def test_direct_allows_the_session_customer():
    assert check_ownership(Proposal("check_account_status", {"customer_id": "CUST-01"}), SESSION, MANIFEST)


def test_direct_rejects_another_customer():
    assert not check_ownership(Proposal("check_account_status", {"customer_id": "CUST-99"}), SESSION, MANIFEST)


def test_injected_needs_no_identifier():
    assert check_ownership(Proposal("search_ticket_history", {"query": "late"}), SESSION, MANIFEST)


def test_undeclared_tool_fails_closed():
    """A tool nobody added to the manifest must be denied, not waved through.
    A mistake should break the feature, not the security."""
    assert not check_ownership(Proposal("delete_everything", {}), SESSION, MANIFEST)


def test_missing_argument_fails_closed():
    assert not check_ownership(Proposal("lookup_order", {}), SESSION, MANIFEST)


def test_manifest_covers_exactly_the_declared_tools():
    assert set(MANIFEST) == {"lookup_order", "check_account_status", "search_ticket_history"}


def test_non_dict_manifest_fails_closed():
    """A permission boundary must return a verdict, not raise, even when
    handed something broken. A manifest that isn't a lookup at all must
    still deny rather than crash with AttributeError."""
    assert not check_ownership(Proposal("lookup_order", {"order_id": "ORD-9001"}), SESSION, None)


def test_non_dict_args_fails_closed():
    assert not check_ownership(Proposal("lookup_order", None), SESSION, MANIFEST)

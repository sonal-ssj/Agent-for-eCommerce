import pytest

from agent.harness.session import SessionContext
from agent.tools.client import GateBypassError, ToolClient
from agent.tools.server import MODEL_TOOL_SCHEMAS

SESSION = SessionContext("SES-1", "CUST-01", "TKT-1", "cli", "normal")


def schema_for(name):
    return next(s for s in MODEL_TOOL_SCHEMAS if s["name"] == name)


def test_history_schema_hides_customer_id():
    """The model has no field to put another customer's ID into."""
    properties = schema_for("search_ticket_history")["input_schema"]["properties"]
    assert "customer_id" not in properties
    assert set(properties) == {"query"}


def test_order_schema_declares_its_required_field():
    schema = schema_for("lookup_order")["input_schema"]
    assert schema["properties"]["order_id"]["type"] == "string"
    assert schema["required"] == ["order_id"]


def test_three_tools_are_exposed():
    assert {s["name"] for s in MODEL_TOOL_SCHEMAS} == {
        "lookup_order", "check_account_status", "search_ticket_history"
    }


def test_lookup_order_returns_order_data():
    result = ToolClient(SESSION).call("lookup_order", {"order_id": "ORD-9001"})
    assert result["status"] == "delayed"
    assert result["delivery_date"] == "2026-08-05"


def test_check_account_status_returns_standing():
    result = ToolClient(SESSION).call("check_account_status", {"customer_id": "CUST-01"})
    assert result["standing"] == "active"


def test_history_search_gets_customer_id_injected():
    """The harness fills it at dispatch — not the model, not server startup."""
    result = ToolClient(SESSION).call("search_ticket_history", {"query": "delivery"})
    assert result["tickets"]
    assert all(t["customer_id"] == "CUST-01" for t in result["tickets"])


def test_tripwire_fires_if_the_gate_was_bypassed():
    """L3 is an alarm, not a check. It should be unreachable in a correct
    system; if it fires, the harness has a bug (system-design.md §5.1)."""
    with pytest.raises(GateBypassError, match="GATE BYPASSED"):
        ToolClient(SESSION).call("lookup_order", {"order_id": "ORD-7777"})


def test_malformed_call_is_rejected_by_the_tool_layer():
    with pytest.raises(Exception):
        ToolClient(SESSION).call("lookup_order", {"order_id": 9001})

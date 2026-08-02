import inspect
from types import SimpleNamespace

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from agent.harness.gate import TOOL_ARGS
from agent.harness.session import SessionContext
from agent.tools import server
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


def test_injected_customer_id_overrides_a_model_supplied_one():
    """The harness fills customer_id at dispatch AFTER copying the model's
    args, so an injected field always wins over anything the model put
    there. If dispatch is ever rewritten as `{injected} | args` (args win
    over injected), a model-supplied customer_id would leak another
    customer's tickets — exactly what this layer exists to prevent."""
    result = ToolClient(SESSION).call(
        "search_ticket_history", {"query": "delivery", "customer_id": "CUST-99"}
    )
    assert result["tickets"]
    assert all(t["customer_id"] == "CUST-01" for t in result["tickets"])


def test_tripwire_fires_if_the_gate_was_bypassed():
    """L3 is an alarm, not a check. It should be unreachable in a correct
    system; if it fires, the harness has a bug (system-design.md §5.1)."""
    with pytest.raises(GateBypassError, match="GATE BYPASSED"):
        ToolClient(SESSION).call("lookup_order", {"order_id": "ORD-7777"})


def test_malformed_call_is_rejected_by_the_tool_layer():
    """Rejected by MCP's own pydantic argument validation (wrapped in
    ToolError by `mcp.call_tool`) — not a hand-written isinstance check."""
    with pytest.raises(ToolError, match="valid string"):
        ToolClient(SESSION).call("lookup_order", {"order_id": 9001})


def test_schema_matches_gate_tool_args_for_every_tool():
    """MODEL_TOOL_SCHEMAS and gate.TOOL_ARGS are independent declarations of
    the same model-visible arguments. The gate DENIES any argument it wasn't
    told to expect, so a property added to one without the other makes the
    gate reject a call the model was explicitly invited to make."""
    for schema in MODEL_TOOL_SCHEMAS:
        name = schema["name"]
        schema_props = set(schema["input_schema"]["properties"])
        assert schema_props == set(TOOL_ARGS[name]), name


def test_search_ticket_history_diverges_from_its_own_signature_by_customer_id():
    """search_ticket_history's model-visible/gate-visible arguments are just
    {"query"} (confirmed equal to gate.TOOL_ARGS above) — but the real
    function also takes `customer_id`, filled by the harness at dispatch.
    That gap is deliberate; assert it explicitly instead of the equality
    test above silently saying nothing about this tool."""
    model_visible = set(schema_for("search_ticket_history")["input_schema"]["properties"])
    real_signature = set(inspect.signature(server.search_ticket_history).parameters)
    assert real_signature - model_visible == {"customer_id"}


def _fake_result(*, is_error=False, content=None, structured_content=None):
    """Stand-in for the `CallToolResult` `mcp.call_tool` returns. Only the
    three attributes `_run_tool` actually reads are present."""
    return SimpleNamespace(
        is_error=is_error,
        content=content or [],
        structured_content=structured_content,
    )


def test_error_result_with_content_raises_runtime_error_carrying_the_message(monkeypatch):
    """A tool-level error surfaces as a RuntimeError carrying the server's
    own message, not the raw wire shape."""
    async def fake_call_tool(name, arguments):
        return _fake_result(is_error=True, content=[SimpleNamespace(text="boom: no such order")])

    monkeypatch.setattr(server.mcp, "call_tool", fake_call_tool)
    with pytest.raises(RuntimeError, match="boom: no such order"):
        ToolClient(SESSION).call("lookup_order", {"order_id": "ORD-9001"})


def test_error_result_with_empty_content_raises_runtime_error_not_indexerror(monkeypatch):
    """An error response with no content must not surface as a bare
    IndexError from indexing an empty list — that is a worse, less
    recognisable failure than the one this dispatch path exists to guard
    against."""
    async def fake_call_tool(name, arguments):
        return _fake_result(is_error=True, content=[])

    monkeypatch.setattr(server.mcp, "call_tool", fake_call_tool)
    with pytest.raises(RuntimeError, match="lookup_order"):
        ToolClient(SESSION).call("lookup_order", {"order_id": "ORD-9001"})


def test_non_json_content_raises_runtime_error_naming_the_tool(monkeypatch):
    """When structured_content is absent and the text content isn't valid
    JSON, the fallback parse must not surface a bare JSONDecodeError."""
    async def fake_call_tool(name, arguments):
        return _fake_result(
            is_error=False,
            content=[SimpleNamespace(text="not json at all")],
            structured_content=None,
        )

    monkeypatch.setattr(server.mcp, "call_tool", fake_call_tool)
    with pytest.raises(RuntimeError, match="lookup_order"):
        ToolClient(SESSION).call("lookup_order", {"order_id": "ORD-9001"})

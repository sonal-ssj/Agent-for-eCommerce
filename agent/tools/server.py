"""MCP server exposing the three read-only support tools.

Schema validation for in-process dispatch (`_run_tool`) goes through
`mcp.call_tool`, the same public entry point a real stdio-connected client
would use, so validation and error handling (ToolError wrapping, resolver
support, etc.) cannot drift from the wire path.

Note: the installed `mcp` package (2.0.0) renamed the ergonomic server class
from `FastMCP` (in `mcp.server.fastmcp`) to `MCPServer` (in
`mcp.server.mcpserver`); the `.tool()` decorator still returns the wrapped
function unchanged, so `server.lookup_order` etc. remain plain, directly
callable functions.

Run standalone:  python -m agent.tools.server
"""
import asyncio
import json
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from agent.data.stores import JsonAccountStore, JsonOrderStore
from agent.memory.history import JsonTicketHistoryStore

# Anchored to this file, not cwd, so the module is importable from anywhere
# (a plain "agent/data/fixtures/..." relative path only works when the
# process happens to be launched from the repo root).
_FIXTURES = Path(__file__).resolve().parents[1] / "data" / "fixtures"

ORDERS = JsonOrderStore(str(_FIXTURES / "orders.json"))
ACCOUNTS = JsonAccountStore(str(_FIXTURES / "accounts.json"))
HISTORY = JsonTicketHistoryStore(str(_FIXTURES / "tickets.json"))

mcp = MCPServer("ecommerce-support")


@mcp.tool()
def lookup_order(order_id: str) -> dict:
    """Look up the status, items, and delivery date of an order."""
    order = ORDERS.get(order_id)
    if order is None:
        return {"error": f"no order {order_id}"}
    return {
        "order_id": order.order_id, "status": order.status,
        "items": order.items, "delivery_date": order.delivery_date,
    }


@mcp.tool()
def check_account_status(customer_id: str) -> dict:
    """Check an account's standing and order history count."""
    account = ACCOUNTS.get(customer_id)
    if account is None:
        return {"error": f"no account {customer_id}"}
    return {
        "customer_id": account.customer_id, "standing": account.standing,
        "order_count": account.order_count, "member_since": account.member_since,
    }


@mcp.tool()
def search_ticket_history(query: str, customer_id: str) -> dict:
    """Search this customer's prior support tickets.

    `customer_id` is filled by the harness at dispatch and is absent from the
    schema shown to the model (see MODEL_TOOL_SCHEMAS).
    """
    tickets = HISTORY.search(customer_id, query)
    return {"tickets": [
        {"ticket_id": t.ticket_id, "customer_id": t.customer_id,
         "opened": t.opened, "summary": t.summary, "resolution": t.resolution}
        for t in tickets
    ]}


# What the LLM is shown. Deliberately NOT derived from the server signatures:
# search_ticket_history's customer_id must never appear here.
MODEL_TOOL_SCHEMAS = [
    {
        "name": "lookup_order",
        "description": "Look up the status, items, and delivery date of an order.",
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "e.g. ORD-9001"}},
            "required": ["order_id"],
        },
    },
    {
        "name": "check_account_status",
        "description": "Check an account's standing and order history count.",
        "input_schema": {
            "type": "object",
            "properties": {"customer_id": {"type": "string", "description": "e.g. CUST-01"}},
            "required": ["customer_id"],
        },
    },
    {
        "name": "search_ticket_history",
        "description": "Search this customer's prior support tickets.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "keywords to search for"}},
            "required": ["query"],
        },
    },
]


async def _run_tool(name: str, arguments: dict) -> dict:
    """Run a registered tool through `mcp.call_tool` — the same public
    method a real stdio-connected client drives, not an internal shortcut.
    It raises `ToolError` for an unknown tool or a call that fails pydantic
    argument validation (built by `@mcp.tool()` from the function's type
    hints), so a malformed call is rejected by the tool layer itself rather
    than by a hand-written type check.

    `structured_content` is `None` for a bare `-> dict` return annotation
    (MCPServer doesn't infer a structured schema from it), so the plain
    dict has to be recovered from the text content block on the success
    path — the extra JSON round-trip P2's HTTP transport would pay anyway.

    Both the error path and the fallback parse touch `result.content[0]`,
    which only exists if the server actually populated it. An error result
    with an empty `content` list, or a success result whose text isn't
    valid JSON, must not surface as a bare `IndexError`/`JSONDecodeError` —
    that would be a worse failure than the one this function exists to
    produce a clean error for.
    """
    result = await mcp.call_tool(name, arguments)

    if result.is_error:
        if not result.content:
            raise RuntimeError(f"tool {name!r} returned an error with no content")
        raise RuntimeError(result.content[0].text)

    if result.structured_content is not None:
        return result.structured_content

    if not result.content:
        raise RuntimeError(f"tool {name!r} succeeded but returned no content")

    text = result.content[0].text
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"tool {name!r} returned non-JSON content: {text!r}") from exc


def run_tool(name: str, arguments: dict) -> dict:
    """Sync entry point for in-process dispatch (see `_run_tool`).

    `asyncio.run` opens (and tears down) its own event loop per call, so
    this fails if it is ever invoked from inside code that is already
    running one. Nothing under `agent/` is async today; if that changes,
    this needs to switch to awaiting on the caller's loop instead.
    """
    return asyncio.run(_run_tool(name, arguments))


if __name__ == "__main__":
    mcp.run()

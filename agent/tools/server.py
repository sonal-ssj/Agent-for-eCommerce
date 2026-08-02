"""MCP server exposing the three read-only support tools.

Schema validation for in-process dispatch (`_run_tool`) is derived from the
same `@mcp.tool()` registration that answers `list_tools` over stdio, so it
cannot drift from the implementation.

Note: the installed `mcp` package (2.0.0) renamed the ergonomic server class
from `FastMCP` (in `mcp.server.fastmcp`) to `MCPServer` (in
`mcp.server.mcpserver`); the `.tool()` decorator still returns the wrapped
function unchanged, so `server.lookup_order` etc. remain plain, directly
callable functions.

Run standalone:  python -m agent.tools.server
"""
import asyncio

from mcp.server.mcpserver import MCPServer

from agent.data.stores import JsonAccountStore, JsonOrderStore
from agent.memory.history import JsonTicketHistoryStore

ORDERS = JsonOrderStore("agent/data/fixtures/orders.json")
ACCOUNTS = JsonAccountStore("agent/data/fixtures/accounts.json")
HISTORY = JsonTicketHistoryStore("agent/data/fixtures/tickets.json")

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
    """Run a registered tool with the same pydantic argument validation a
    real MCP client would trigger over stdio (`Tool.fn_metadata`, built by
    `@mcp.tool()` from the function's type hints). Used by `ToolClient` for
    in-process dispatch so a malformed call is rejected by the tool layer
    itself rather than by a hand-written type check.
    """
    tool = mcp._tool_manager.get_tool(name)
    if tool is None:
        raise ValueError(f"no such tool {name!r}")
    return await tool.fn_metadata.call_fn_with_arg_validation(
        tool.fn, tool.is_async, arguments, None,
    )


def run_tool(name: str, arguments: dict) -> dict:
    """Sync entry point for in-process dispatch (see `_run_tool`)."""
    return asyncio.run(_run_tool(name, arguments))


if __name__ == "__main__":
    mcp.run()

from agent.harness.session import SessionContext
from agent.tools import server

# Arguments the harness fills at dispatch. The model never sees these fields
# (they are absent from MODEL_TOOL_SCHEMAS).
INJECTED_ARGS = {"search_ticket_history": ("customer_id",)}

_TOOL_NAMES = {s["name"] for s in server.MODEL_TOOL_SCHEMAS}


class GateBypassError(RuntimeError):
    """L3 tripwire. Fires only if a call reaches the tool layer that the gate
    (L1/L2, upstream in the harness) should already have refused. It is
    unreachable in a correct system — a permission check belongs at the gate,
    not here. If this fires, the harness has a bug, not the request."""


class ToolClient:
    """Dispatches to the MCP tools, filling harness-owned arguments on the way
    out. In P1 the tools are called in-process through `mcp.call_tool`, the
    same public entry point a real stdio-connected client uses; the P2 HTTP
    transport swap changes only this class.
    """

    def __init__(self, session: SessionContext) -> None:
        self._session = session
        self._orders = server.ORDERS

    def _assert_gate_held(self, tool: str, args: dict) -> None:
        """Not a permission check — an alarm. By the time this runs the gate
        has already passed, so a failure here means the harness has a bug."""
        owner = None
        if tool == "lookup_order":
            owner = self._orders.owner_of(args.get("order_id", ""))
        elif tool == "check_account_status":
            owner = args.get("customer_id")
        if owner is not None and owner != self._session.customer_id:
            raise GateBypassError(
                f"GATE BYPASSED: {tool}{args} reached the tool layer for "
                f"{self._session.customer_id} but belongs to {owner}"
            )

    def call(self, tool: str, args: dict) -> dict:
        if tool not in _TOOL_NAMES:
            raise ValueError(f"no such tool {tool!r}")
        self._assert_gate_held(tool, args)
        # Copy first, THEN overwrite with harness-owned values — so an
        # injected field always wins over anything a model happened to put
        # in `args` (e.g. a stray customer_id). Do not "simplify" this to
        # `{**injected, **args}` / `injected | args`: that flips the
        # precedence and lets a model-supplied value survive, which is
        # exactly the cross-customer leak this layer exists to prevent (see
        # test_injected_customer_id_overrides_a_model_supplied_one).
        filled = dict(args)
        for name in INJECTED_ARGS.get(tool, ()):
            filled[name] = self._session.customer_id
        return server.run_tool(tool, filled)

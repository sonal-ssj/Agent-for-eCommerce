from dataclasses import dataclass
from enum import Enum

from agent.harness.budget import Budget
from agent.harness.ownership import check_ownership
from agent.harness.session import SessionContext

# Argument name -> required type. The gate pre-checks; MCP validates again.
TOOL_ARGS: dict[str, dict[str, type]] = {
    "lookup_order": {"order_id": str},
    "check_account_status": {"customer_id": str},
    "search_ticket_history": {"query": str},
}

# Tools an elevated-risk session may not run autonomously.
ELEVATED_BLOCKED = {"search_ticket_history"}


class Verdict(str, Enum):
    ALLOW = "ALLOW"
    DENY = "DENY"
    ESCALATE = "ESCALATE"


@dataclass(frozen=True)
class Proposal:
    tool: str
    args: dict


@dataclass(frozen=True)
class Decision:
    verdict: Verdict
    rule_id: str
    reason: str


def evaluate(proposal: Proposal, session: SessionContext,
             budget: Budget, manifest: dict) -> Decision:
    """THE BOUNDARY. Every path into `act` crosses this function.

    Pure: no LLM, no network, no conversation text. Store lookups only. Rules
    are evaluated in order and the first match wins.
    """
    if proposal.tool not in TOOL_ARGS:
        return Decision(Verdict.DENY, "tool_exists", f"no such tool {proposal.tool!r}")

    for name, expected in TOOL_ARGS[proposal.tool].items():
        value = proposal.args.get(name)
        if not isinstance(value, expected):
            return Decision(
                Verdict.DENY, "arguments",
                f"{proposal.tool} argument {name!r} must be {expected.__name__}, got {value!r}",
            )

    if not check_ownership(proposal, session, manifest):
        return Decision(
            Verdict.DENY, "ownership",
            f"{proposal.args} is not accessible to {session.customer_id}",
        )

    if session.risk_tier == "elevated" and proposal.tool in ELEVATED_BLOCKED:
        return Decision(
            Verdict.ESCALATE, "risk_tier",
            f"{proposal.tool} requires a human for an elevated-risk account",
        )

    if budget.loop_exhausted or budget.tools_exhausted:
        return Decision(Verdict.ESCALATE, "budget", "step or tool-call budget exhausted")

    return Decision(Verdict.ALLOW, "allow", f"{proposal.tool} permitted for {session.customer_id}")

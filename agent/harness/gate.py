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
    are evaluated in order and the first match wins:
    tool_exists -> arguments -> manifest -> ownership -> risk_tier -> budget -> allow.
    """
    if proposal.tool not in TOOL_ARGS:
        return Decision(Verdict.DENY, "tool_exists", f"no such tool {proposal.tool!r}")

    expected_args = TOOL_ARGS[proposal.tool]

    if not isinstance(proposal.args, dict):
        return Decision(
            Verdict.DENY, "arguments",
            f"{proposal.tool} args must be a dict, got {type(proposal.args).__name__}",
        )

    # An argument the manifest never declared cannot be trusted to mean what
    # it looks like it means (e.g. a model-supplied `customer_id` on a tool
    # whose identity is meant to be `Injected` by the harness, not proposed).
    # Reject it outright rather than silently ignoring or passing it on.
    undeclared = sorted(set(proposal.args) - set(expected_args))
    if undeclared:
        return Decision(
            Verdict.DENY, "arguments",
            f"{proposal.tool} received undeclared argument {undeclared[0]!r}",
        )

    for name, expected in expected_args.items():
        value = proposal.args.get(name)
        if not isinstance(value, expected):
            return Decision(
                Verdict.DENY, "arguments",
                f"{proposal.tool} argument {name!r} must be {expected.__name__}, got {value!r}",
            )

    if proposal.tool not in manifest:
        # A tool declared in TOOL_ARGS but never given a manifest entry is a
        # configuration error, not an ownership violation - keep the audit
        # trail honest about which one happened. check_ownership's own
        # fail-closed behaviour for unknown tools stays as a second layer.
        return Decision(
            Verdict.DENY, "manifest",
            f"{proposal.tool} has no ownership manifest entry",
        )

    if not check_ownership(proposal, session, manifest):
        return Decision(
            Verdict.DENY, "ownership",
            f"{proposal.args} is not accessible to {session.customer_id}",
        )

    if proposal.tool in ELEVATED_BLOCKED and session.risk_tier != "normal":
        # Fail closed on the risk tier too: only a recognised "normal" tier is
        # treated as unrestricted. Any other value - "elevated", a typo, a
        # future tier nobody taught this function about - is restricted.
        return Decision(
            Verdict.ESCALATE, "risk_tier",
            f"{proposal.tool} requires a human unless risk_tier is 'normal'",
        )

    if budget.loop_exhausted or budget.tools_exhausted:
        return Decision(Verdict.ESCALATE, "budget", "step or tool-call budget exhausted")

    return Decision(Verdict.ALLOW, "allow", f"{proposal.tool} permitted for {session.customer_id}")

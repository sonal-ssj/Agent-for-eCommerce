import traceback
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

    Total: a permission boundary must return a Decision, never raise. Named
    guards handle every malformed shape we can enumerate; the try/except is
    the backstop for the ones we can't (a session or budget object missing
    the attributes it's supposed to have, etc) - fail closed on confusion
    rather than let a caller's broad `except` turn a crash into an
    unaccounted-for path. KeyboardInterrupt and SystemExit are deliberately
    let through: swallowing them would mean Ctrl-C stops working.
    """
    try:
        return _evaluate(proposal, session, budget, manifest)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:
        return Decision(Verdict.DENY, "internal_error", _describe(exc))


def _describe(exc: BaseException) -> str:
    """Best-effort description of an unexpected failure, safe even if the
    exception itself is hostile. Includes the innermost frame so a genuine
    defect (a typo'd attribute, say) leaves enough in the audit log to find
    without a reproduction - it should never look like an ordinary DENY."""
    try:
        summary = repr(exc)
    except Exception:
        summary = type(exc).__name__

    try:
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        location = f"{frame.filename}:{frame.lineno} in {frame.name}"
    except Exception:
        location = "unknown location"

    return f"{summary} at {location}"


def _evaluate(proposal: Proposal, session: SessionContext,
              budget: Budget, manifest: dict) -> Decision:
    if type(proposal.tool) is not str:
        # This is a "no such tool" fault, not a malformed-argument one - the
        # audit record should say what actually went wrong.
        return Decision(
            Verdict.DENY, "tool_exists",
            f"tool must be a str, got {type(proposal.tool).__name__}",
        )

    if proposal.tool not in TOOL_ARGS:
        return Decision(Verdict.DENY, "tool_exists", f"no such tool {proposal.tool!r}")

    expected_args = TOOL_ARGS[proposal.tool]

    # Exact type, not isinstance: a dict *subclass* can override __iter__,
    # __contains__, or get() (a "HidingDict" that lies about its own keys, or
    # a stateful get() that returns a different value on the second read
    # than the first) and would sail through an isinstance check while
    # deciding the outcome underneath it. A legitimate, JSON-decoded args
    # object is always a plain dict.
    if type(proposal.args) is not dict:
        return Decision(
            Verdict.DENY, "arguments",
            f"{proposal.tool} args must be a dict, got {type(proposal.args).__name__}",
        )

    # Keys arrive as JSON-decoded strings from a legitimate caller. A key
    # whose *type* isn't exactly str (a str subclass with a forged __hash__/
    # __eq__, for instance) can impersonate a declared key during the set
    # and dict lookups below without ever being a plain string, so it is
    # rejected before either of those operations runs.
    if not all(type(key) is str for key in proposal.args):
        return Decision(
            Verdict.DENY, "arguments",
            f"{proposal.tool} received a non-string argument key",
        )

    # An argument the manifest never declared cannot be trusted to mean what
    # it looks like it means (e.g. a model-supplied `customer_id` on a tool
    # whose identity is meant to be `Injected` by the harness, not proposed).
    # Reject it outright rather than silently ignoring or passing it on.
    # Sorted by repr, not by value: undeclared keys can be of mixed types
    # (though the check above now guarantees they're all str) and repr is
    # always comparable, so this can never raise regardless.
    undeclared = sorted(set(proposal.args) - set(expected_args), key=repr)
    if undeclared:
        return Decision(
            Verdict.DENY, "arguments",
            f"{proposal.tool} received undeclared argument {undeclared[0]!r}",
        )

    # Every declared argument today is typed `str` in TOOL_ARGS, so this
    # loop being the only thing enforcing "argument present" (via the type
    # check rejecting None) holds. If a future tool ever declared an
    # argument whose expected type accepts None, that argument would need
    # its own presence check - this loop wouldn't provide one.
    for name, expected in expected_args.items():
        value = proposal.args.get(name)
        # Identity, not structure: a str *subclass* overriding __eq__ (e.g.
        # one that always compares equal) would still satisfy isinstance()
        # and then win the ownership comparison downstream via Python's
        # subclass-reflection rule. Exact type identity closes that off -
        # a legitimate, JSON-decoded argument is always the exact type.
        if type(value) is not expected:
            return Decision(
                Verdict.DENY, "arguments",
                f"{proposal.tool} argument {name!r} must be {expected.__name__}, got {value!r}",
            )

    if type(manifest) is not dict:
        return Decision(Verdict.DENY, "manifest", "ownership manifest is not available")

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

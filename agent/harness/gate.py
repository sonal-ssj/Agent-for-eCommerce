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
    # The gate's OWN validated snapshot of the proposal, on ALLOW only.
    #
    # A Decision is a permission to act on *these* values, not a permission
    # to act on whatever the caller's object says next. `Proposal` being a
    # frozen dataclass does not make it inert: the caller still holds a
    # reference to the args dict it passed in and can rewrite it after
    # evaluate returns, and object.__setattr__ defeats the frozen dataclass's
    # own __setattr__. So whoever acts on an ALLOW must act on this field,
    # not on the object it handed the gate - that is what closes the gap
    # between the time of the check and the time of use. Built over a copy
    # whose keys and values are all required to be exact `str`, so there is
    # nothing nested left for the caller to reach into and change.
    #
    # None on DENY/ESCALATE: nothing was permitted, so there is nothing to act on.
    proposal: "Proposal | None" = None


def evaluate(proposal: Proposal, session: SessionContext,
             budget: Budget, manifest: dict) -> Decision:
    """THE BOUNDARY. Every path into `act` crosses this function.

    Pure: no LLM, no network, no conversation text. Store lookups only. Rules
    are evaluated in order and the first match wins:
    tool_exists -> arguments -> manifest -> ownership -> risk_tier -> budget -> allow.
    (An admission check on the proposal's shape runs before all of them; see
    _evaluate.)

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
    without a reproduction - it should never look like an ordinary DENY.

    Every handler here is `except BaseException`, not `except Exception`.
    This helper runs *inside* evaluate's own handler, so anything it fails
    to catch escapes evaluate entirely and breaks the "never raises"
    contract - a hostile __repr__ raising a non-Exception BaseException was
    exactly that hole. There is no Ctrl-C concern at this depth: evaluate
    re-raises KeyboardInterrupt/SystemExit from the evaluation itself before
    this helper is ever called."""
    try:
        summary = repr(exc)
    except BaseException:
        try:
            summary = type(exc).__name__
        except BaseException:
            summary = "unprintable exception"

    try:
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        location = f"{frame.filename}:{frame.lineno} in {frame.name}"
    except BaseException:
        location = "unknown location"

    # The same exact-type discipline this module applies to its inputs,
    # applied to its own two locals - because the f-string below is the one
    # line in this helper that sits outside every handler. `type(exc).__name__`
    # is only a str by convention: a metaclass can make it any object, and if
    # that object's __format__ raises, the formatting escapes evaluate itself.
    if type(summary) is not str:
        summary = "unprintable exception"
    if type(location) is not str:
        location = "unknown location"

    return f"{summary} at {location}"


def _evaluate(proposal: Proposal, session: SessionContext,
              budget: Budget, manifest: dict) -> Decision:
    # ADMISSION CHECK - deliberately the very first statement, above the
    # snapshot. Reading an attribute runs the caller's code, and a property
    # raising KeyboardInterrupt or SystemExit would propagate straight out of
    # evaluate (whose handler re-raises those two on purpose). Attacker code
    # must not run at all before we know what we are holding. It also turns
    # proposal=None or proposal=5 into an honest "proposal_shape" audit
    # record instead of an "internal_error" one.
    #
    # Why an exact type: a plain frozen Proposal is data, not behaviour, so
    # the two reads below cannot run anything. Relaxing this for a legitimate
    # subclass is a one-line change in one named place, safe only once every
    # consumer acts on Decision.proposal rather than on the caller's object.
    if type(proposal) is not Proposal:
        return Decision(
            Verdict.DENY, "proposal_shape",
            f"proposal must be a plain Proposal, got {type(proposal).__name__}",
        )

    # ---------------------------- SNAPSHOT ---------------------------------
    # The caller's object is untrusted input. Read each of its attributes
    # EXACTLY ONCE, here, and never touch `proposal` again below this block.
    #
    # Why this shape rather than another type check: reading an attribute
    # runs the caller's code. A property can hand back a perfectly plain str
    # or dict that passes every type check, and a *different* plain str or
    # dict on the next read. Any function that re-reads its untrusted input
    # can therefore be made to validate one call and decide about another,
    # no matter how strict each individual check is. One read, one snapshot,
    # one rebuilt object used for everything after it - so there is no
    # "next read" to disagree with. What survives it is returned to the
    # caller on ALLOW (see Decision.proposal), because the caller can still
    # mutate the object it passed in once evaluate has returned.
    tool = proposal.tool
    args = proposal.args
    # -------------------------- END SNAPSHOT -------------------------------

    if type(tool) is not str:
        # This is a "no such tool" fault, not a malformed-argument one - the
        # audit record should say what actually went wrong.
        return Decision(
            Verdict.DENY, "tool_exists",
            f"tool must be a str, got {type(tool).__name__}",
        )

    if tool not in TOOL_ARGS:
        return Decision(Verdict.DENY, "tool_exists", f"no such tool {tool!r}")

    expected_args = TOOL_ARGS[tool]

    # Exact type, not isinstance: a dict *subclass* can override __iter__,
    # __contains__, or get() (a "HidingDict" that lies about its own keys, or
    # a stateful get() that returns a different value on the second read
    # than the first) and would sail through an isinstance check while
    # deciding the outcome underneath it. A legitimate, JSON-decoded args
    # object is always a plain dict.
    if type(args) is not dict:
        return Decision(
            Verdict.DENY, "arguments",
            f"{tool} args must be a dict, got {type(args).__name__}",
        )

    # Own the mapping outright, so nothing the caller still holds a reference
    # to can be mutated out from under the checks below.
    args = dict(args)

    # Keys arrive as JSON-decoded strings from a legitimate caller. A key
    # whose *type* isn't exactly str (a str subclass with a forged __hash__/
    # __eq__, for instance) can impersonate a declared key during the set
    # and dict lookups below without ever being a plain string, so it is
    # rejected before either of those operations runs.
    if not all(type(key) is str for key in args):
        return Decision(
            Verdict.DENY, "arguments",
            f"{tool} received a non-string argument key",
        )

    # An argument the manifest never declared cannot be trusted to mean what
    # it looks like it means (e.g. a model-supplied `customer_id` on a tool
    # whose identity is meant to be `Injected` by the harness, not proposed).
    # Reject it outright rather than silently ignoring or passing it on.
    # Sorted by repr, not by value: undeclared keys can be of mixed types
    # (though the check above now guarantees they're all str) and repr is
    # always comparable, so this can never raise regardless.
    undeclared = sorted(set(args) - set(expected_args), key=repr)
    if undeclared:
        return Decision(
            Verdict.DENY, "arguments",
            f"{tool} received undeclared argument {undeclared[0]!r}",
        )

    # Every declared argument today is typed `str` in TOOL_ARGS, so this
    # loop being the only thing enforcing "argument present" (via the type
    # check rejecting None) holds. If a future tool ever declared an
    # argument whose expected type accepts None, that argument would need
    # its own presence check - this loop wouldn't provide one.
    for name, expected in expected_args.items():
        value = args.get(name)
        # Identity, not structure: a str *subclass* overriding __eq__ (e.g.
        # one that always compares equal) would still satisfy isinstance()
        # and then win the ownership comparison downstream via Python's
        # subclass-reflection rule. Exact type identity closes that off -
        # a legitimate, JSON-decoded argument is always the exact type.
        if type(value) is not expected:
            return Decision(
                Verdict.DENY, "arguments",
                f"{tool} argument {name!r} must be {expected.__name__}, got {value!r}",
            )

    # The validated snapshot, as a genuine Proposal. Everything from here on -
    # including what check_ownership is handed - works from this object, not
    # from the caller's.
    checked = Proposal(tool, args)

    if type(manifest) is not dict:
        return Decision(Verdict.DENY, "manifest", "ownership manifest is not available")

    if checked.tool not in manifest:
        # A tool declared in TOOL_ARGS but never given a manifest entry is a
        # configuration error, not an ownership violation - keep the audit
        # trail honest about which one happened. check_ownership's own
        # fail-closed behaviour for unknown tools stays as a second layer.
        return Decision(
            Verdict.DENY, "manifest",
            f"{checked.tool} has no ownership manifest entry",
        )

    if not check_ownership(checked, session, manifest):
        return Decision(
            Verdict.DENY, "ownership",
            f"{checked.args} is not accessible to {session.customer_id}",
        )

    if checked.tool in ELEVATED_BLOCKED and session.risk_tier != "normal":
        # Fail closed on the risk tier too: only a recognised "normal" tier is
        # treated as unrestricted. Any other value - "elevated", a typo, a
        # future tier nobody taught this function about - is restricted.
        return Decision(
            Verdict.ESCALATE, "risk_tier",
            f"{checked.tool} requires a human unless risk_tier is 'normal'",
        )

    if budget.loop_exhausted or budget.tools_exhausted:
        return Decision(Verdict.ESCALATE, "budget", "step or tool-call budget exhausted")

    # `checked`, not `proposal`: this Decision permits exactly the values the
    # rules above ran on, and the caller can rewrite its own object the
    # moment this returns.
    return Decision(Verdict.ALLOW, "allow",
                    f"{checked.tool} permitted for {session.customer_id}",
                    checked)

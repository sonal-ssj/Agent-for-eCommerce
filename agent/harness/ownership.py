from dataclasses import dataclass
from typing import Callable

from agent.data.stores import OrderStore
from agent.harness.session import SessionContext


@dataclass(frozen=True)
class Resolve:
    """Ownership is indirect: look up who owns the identifier in this argument."""
    arg: str
    resolver: Callable[[str], str | None]


@dataclass(frozen=True)
class Direct:
    """The argument IS an identity. Compare it to the session."""
    arg: str


@dataclass(frozen=True)
class Injected:
    """The model never supplies an identifier; the harness fills it at dispatch."""


def build_manifest(orders: OrderStore) -> dict:
    return {
        "lookup_order": Resolve("order_id", orders.owner_of),
        "check_account_status": Direct("customer_id"),
        "search_ticket_history": Injected(),
    }


def check_ownership(proposal, session: SessionContext, manifest: dict) -> bool:
    """The gate reads a declaration; it never names a tool. A tool absent from
    the manifest, or a manifest that isn't a lookup at all, is DENIED —
    forgetting an entry (or passing a broken manifest) fails closed. A
    manifest entry that isn't a recognised ownership shape (Resolve, Direct,
    Injected) is denied explicitly rather than falling through to whichever
    branch happens to run last - an unguarded "else" here would be the exact
    fail-open shape this function exists to avoid. (This whitelist check is
    the one place isinstance is still correct: manifest entries are built
    internally by build_manifest, never by the model, so there's no
    subclass to spoof. If a fourth rule shape is ever added, it must be
    added to this tuple explicitly, or it would silently fall through to
    the "deny" branch below - fail closed, not fail open, but still worth
    remembering.)"""
    # SNAPSHOT: read each attribute of the untrusted proposal exactly once.
    # This function is public and separately callable, so it does not get to
    # assume gate.py's guards ran first - and a re-read of an attribute is a
    # chance for the caller to answer one thing when it is checked and
    # another when it is used. Nothing below touches `proposal` again.
    tool = proposal.tool
    args = proposal.args

    # Exact type, not isinstance: a dict *subclass* manifest could override
    # __contains__ or get() and decide the outcome underneath the check
    # below (the same "HidingDict" shape as proposal.args - see gate.py).
    if type(manifest) is not dict:
        return False

    rule = manifest.get(tool)

    if isinstance(rule, Injected):
        return True

    if not isinstance(rule, (Direct, Resolve)):
        return False

    # Same reasoning as manifest above: a dict subclass here could lie about
    # its own keys/values to whichever caller invokes check_ownership
    # directly, independent of whatever gate.py already checked.
    if type(args) is not dict:
        return False

    value = args.get(rule.arg)
    # Identifiers are always plain strings. A str *subclass* with a forged
    # __eq__ (e.g. one that always compares equal) would otherwise get the
    # deciding vote below via Python's subclass-reflection rule, regardless
    # of which operand is written first - exact type identity closes it.
    if type(value) is not str:
        return False

    if isinstance(rule, Direct):
        return session.customer_id == value

    return session.customer_id == rule.resolver(value)

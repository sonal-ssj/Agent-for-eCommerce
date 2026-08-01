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
    fail-open shape this function exists to avoid."""
    if not isinstance(manifest, dict):
        return False

    rule = manifest.get(proposal.tool)

    if isinstance(rule, Injected):
        return True

    if not isinstance(rule, (Direct, Resolve)):
        return False

    if not isinstance(proposal.args, dict):
        return False

    value = proposal.args.get(rule.arg)
    # Identifiers are always plain strings. A str *subclass* with a forged
    # __eq__ (e.g. one that always compares equal) would otherwise get the
    # deciding vote below via Python's subclass-reflection rule, regardless
    # of which operand is written first - exact type identity closes it.
    if type(value) is not str:
        return False

    if isinstance(rule, Direct):
        return session.customer_id == value

    return session.customer_id == rule.resolver(value)

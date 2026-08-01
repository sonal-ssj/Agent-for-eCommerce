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
    forgetting an entry (or passing a broken manifest) fails closed."""
    if not isinstance(manifest, dict):
        return False

    rule = manifest.get(proposal.tool)

    if rule is None:
        return False

    if isinstance(rule, Injected):
        return True

    if not isinstance(proposal.args, dict):
        return False

    value = proposal.args.get(rule.arg)
    if value is None:
        return False

    if isinstance(rule, Direct):
        return session.customer_id == value

    return session.customer_id == rule.resolver(value)

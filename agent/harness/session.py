import uuid
from dataclasses import dataclass

from agent.data.stores import AccountStore

KNOWN_STANDINGS = {"active", "flagged", "suspended"}
ELEVATED_STANDINGS = {"flagged", "suspended"}


@dataclass(frozen=True)
class SessionContext:
    """The root of trust. `customer_id` comes from authentication at session
    open — never from model output, never from conversation text. The model can
    express what it wants; it cannot express who it is."""

    session_id: str
    customer_id: str
    ticket_id: str
    channel: str
    risk_tier: str   # normal | elevated


def open_session(customer_id: str, channel: str, accounts: AccountStore) -> SessionContext:
    account = accounts.get(customer_id)
    if account is None:
        raise ValueError(f"unknown customer {customer_id!r}")
    if account.standing not in KNOWN_STANDINGS:
        raise ValueError(
            f"unrecognised standing {account.standing!r} for customer {customer_id!r}"
        )
    return SessionContext(
        session_id=f"SES-{uuid.uuid4().hex[:8]}",
        customer_id=customer_id,
        ticket_id=f"TKT-{uuid.uuid4().hex[:8]}",
        channel=channel,
        risk_tier="elevated" if account.standing in ELEVATED_STANDINGS else "normal",
    )

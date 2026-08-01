import json
from pathlib import Path
from typing import Protocol

from agent.data.models import Ticket


class TicketHistoryStore(Protocol):
    def header_for(self, customer_id: str) -> str: ...
    def search(self, customer_id: str, query: str) -> list[Ticket]: ...


class JsonTicketHistoryStore:
    """Two-tier long-term memory. `header_for` is the always-injected signpost;
    `search` is the filing cabinet the model opens only when it needs detail."""

    def __init__(self, path: str) -> None:
        self._tickets = [Ticket(**t) for t in json.loads(Path(path).read_text())]

    def _for(self, customer_id: str) -> list[Ticket]:
        return [t for t in self._tickets if t.customer_id == customer_id]

    def header_for(self, customer_id: str) -> str:
        mine = sorted(self._for(customer_id), key=lambda t: t.opened)
        if not mine:
            return f"{customer_id} · no prior tickets"
        latest = mine[-1]
        return (
            f"{customer_id} · {len(mine)} prior tickets · "
            f"most recent {latest.opened}: {latest.resolution}"
        )

    def search(self, customer_id: str, query: str) -> list[Ticket]:
        terms = query.lower().split()
        return [
            t for t in self._for(customer_id)
            if any(term in f"{t.summary} {t.resolution}".lower() for term in terms)
        ]

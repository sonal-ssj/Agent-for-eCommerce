import json
from pathlib import Path
from typing import Protocol

from agent.data.models import Account, Order


class OrderStore(Protocol):
    def get(self, order_id: str) -> Order | None: ...
    def owner_of(self, order_id: str) -> str | None: ...


class AccountStore(Protocol):
    def get(self, customer_id: str) -> Account | None: ...


class JsonOrderStore:
    """Ask questions, don't index. Every access goes through a method so the
    SQL implementation in P2 is a new class, not a rewrite of every caller."""

    def __init__(self, path: str) -> None:
        raw = json.loads(Path(path).read_text())
        self._orders = {k: Order(**v) for k, v in raw.items()}

    def get(self, order_id: str) -> Order | None:
        return self._orders.get(order_id)

    def owner_of(self, order_id: str) -> str | None:
        order = self._orders.get(order_id)
        return order.customer_id if order else None

    def all_ids(self) -> list[str]:
        return list(self._orders)


class JsonAccountStore:
    def __init__(self, path: str) -> None:
        raw = json.loads(Path(path).read_text())
        self._accounts = {k: Account(**v) for k, v in raw.items()}

    def get(self, customer_id: str) -> Account | None:
        return self._accounts.get(customer_id)

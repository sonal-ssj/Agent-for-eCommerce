from dataclasses import dataclass


@dataclass(frozen=True)
class Order:
    order_id: str
    customer_id: str
    status: str          # placed | shipped | delayed | delivered | returned
    items: list[str]
    delivery_date: str   # ISO date


@dataclass(frozen=True)
class Account:
    customer_id: str
    standing: str        # active | flagged | suspended
    order_count: int
    member_since: str


@dataclass(frozen=True)
class Ticket:
    ticket_id: str
    customer_id: str
    opened: str
    summary: str
    resolution: str

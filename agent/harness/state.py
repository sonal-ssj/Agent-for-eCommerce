import operator
from dataclasses import dataclass
from typing import Annotated, Any, Callable, TypedDict

from agent.data.stores import AccountStore, OrderStore
from agent.harness.budget import Budget
from agent.harness.session import SessionContext
from agent.knowledge.retriever import Retriever
from agent.memory.history import TicketHistoryStore
from agent.observability.trace import Tracer

TAU_INTENT = 0.4
HIGH_RISK_INTENTS = {"refund_request"}
LABELS = ["order_status", "delivery_issue", "refund_request",
          "subscription_account", "out_of_scope"]


class AgentState(TypedDict, total=False):
    # `messages` and `tool_results` ACCUMULATE. Without operator.add, invoking
    # the graph for turn 2 would replace the list and turn 1 would be silently
    # lost — the short-term memory requirement would fail with no error.
    # Nodes returning these must return ONLY the new items, never the full list.
    messages: Annotated[list[dict], operator.add]
    tool_results: Annotated[list[dict], operator.add]

    # Everything below is replaced on each write.
    history_header: str
    intents: list[tuple[str, float]]
    chunks: list[dict]
    abstained: bool
    proposal: dict | None
    gate_decision: dict | None
    answer: str
    escalation_reason: str


@dataclass
class Deps:
    """Injected once at graph construction. Nodes never reach for globals."""
    session: SessionContext
    budget: Budget
    llm: Callable[..., Any]   # gateway callable; model already bound via partial
    retriever: Retriever
    orders: OrderStore
    accounts: AccountStore
    history: TicketHistoryStore
    manifest: dict[str, Any]
    tools: Any            # ToolClient
    tracer: Tracer

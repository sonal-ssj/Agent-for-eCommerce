"""Interactive entry point for the order-support agent.

Run:  python -m agent.cli --customer CUST-01 --retriever hybrid

Needs ANTHROPIC_API_KEY (or whichever provider key --model implies) set in
the environment or a .env file loaded some other way. Nothing else is
required: Langfuse tracing is opt-in (see agent/observability/langfuse_handler.py)
and the audit trace under traces/ is always written regardless.
"""
import argparse
import functools

from agent.data.stores import JsonAccountStore, JsonOrderStore
from agent.harness.budget import Budget
from agent.harness.graph import build_graph
from agent.harness.ownership import build_manifest
from agent.harness.session import open_session
from agent.harness.state import Deps
from agent.knowledge.retriever import build_retriever
from agent.memory.history import JsonTicketHistoryStore
from agent.observability.langfuse_handler import build_callbacks
from agent.observability.trace import Tracer
from agent.tools.client import ToolClient
from llm_gateway import call_llm_sync

CORPUS = "agent/knowledge/corpus"
ORDERS_FIXTURE = "agent/data/fixtures/orders.json"
ACCOUNTS_FIXTURE = "agent/data/fixtures/accounts.json"
TICKETS_FIXTURE = "agent/data/fixtures/tickets.json"

# Provider-prefixed model string for llm_gateway.call_llm_sync — see
# docs/design-decisions.md #25/#27: no provider classes, the model string
# alone picks the provider, and Deps.llm is this gateway bound via partial.
DEFAULT_MODEL = "anthropic/claude-sonnet-5"


def build_deps(customer_id: str, retriever_name: str, trace_path: str,
               model: str = DEFAULT_MODEL) -> Deps:
    """Wires one session's worth of dependencies for a real customer.

    Mirrors tests/test_nodes.py::build_deps and tests/test_graph_flow.py's
    import of it — same construction order, same stores, same manifest — with
    two swaps for production use: the real gateway callable in place of
    FakeLLM, and a tracer that persists to `trace_path` instead of a disposable
    tmp_path.
    """
    orders = JsonOrderStore(ORDERS_FIXTURE)
    accounts = JsonAccountStore(ACCOUNTS_FIXTURE)
    session = open_session(customer_id, "cli", accounts)
    return Deps(
        session=session,
        budget=Budget(),
        llm=functools.partial(call_llm_sync, model=model),
        retriever=build_retriever(retriever_name, CORPUS),
        orders=orders,
        accounts=accounts,
        history=JsonTicketHistoryStore(TICKETS_FIXTURE),
        manifest=build_manifest(orders),
        tools=ToolClient(session),
        tracer=Tracer(trace_path),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="E-commerce order support agent")
    parser.add_argument("--customer", default="CUST-01",
                        help="Customer ID from agent/data/fixtures/accounts.json")
    parser.add_argument("--retriever", default="hybrid", choices=["bm25", "vector", "hybrid"])
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="Provider-prefixed model string for llm_gateway, "
                             "e.g. anthropic/claude-sonnet-5, groq/llama-3.3-70b-versatile")
    parser.add_argument("--trace", default="traces/trace.jsonl")
    args = parser.parse_args()

    deps = build_deps(args.customer, args.retriever, args.trace, args.model)
    graph = build_graph(deps)
    config = {"configurable": {"thread_id": deps.session.ticket_id},
              "callbacks": build_callbacks()}

    print(f"Ticket {deps.session.ticket_id} · customer {deps.session.customer_id} "
          f"· retriever {args.retriever} · model {args.model}. Ctrl-C to exit.\n")

    while True:
        try:
            question = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not question:
            continue
        # Loop budget is per-turn (system-design.md §4.4) — reset before
        # every new question, never carried over from the previous one.
        deps.budget.start_turn()
        state = graph.invoke({"messages": [{"role": "user", "content": question}]}, config)
        print(f"\nagent > {state['answer']}\n")


if __name__ == "__main__":
    main()

"""The only place edges are declared.

No prebuilt agent-executor and no prebuilt tool-dispatch node — both of those
run a model's proposed tool call automatically, which is exactly the boundary
this design exists to enforce. `act` is hand-written here and reachable only
through `gate` — see tests/test_graph_topology.py, which walks the compiled
graph's structure and fails the build if a future edit ever adds a second
path into `act`, and separately greps this file's source for the two banned
names so even a docstring mention of them would be caught.
"""
from functools import partial

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agent.harness import nodes
from agent.harness.state import AgentState, Deps

NODE_NAMES = ["classify", "retrieve", "decide", "gate", "act",
              "deny_feedback", "respond", "escalate"]


def build_graph(deps: Deps):
    builder = StateGraph(AgentState)

    for name, function in (
        ("classify", nodes.classify),
        ("retrieve", nodes.retrieve),
        ("decide", nodes.decide),
        ("gate", nodes.gate_node),
        ("act", nodes.act),
        ("deny_feedback", nodes.deny_feedback),
        ("respond", nodes.respond),
        ("escalate", nodes.escalate),
    ):
        builder.add_node(name, partial(function, deps=deps))

    builder.add_edge(START, "classify")
    builder.add_edge("classify", "retrieve")
    builder.add_edge("retrieve", "decide")

    # decide never reaches act directly. The only outbound path towards a
    # tool call is "gate" — everything act does is gated on that verdict.
    builder.add_conditional_edges(
        "decide", nodes.route_after_decide,
        {"gate": "gate", "respond": "respond", "escalate": "escalate"},
    )
    builder.add_conditional_edges(
        "gate", nodes.route_after_gate,
        {"act": "act", "deny_feedback": "deny_feedback", "escalate": "escalate"},
    )

    builder.add_edge("act", "decide")
    builder.add_edge("deny_feedback", "decide")
    builder.add_edge("respond", END)
    builder.add_edge("escalate", END)

    return builder.compile(checkpointer=MemorySaver())

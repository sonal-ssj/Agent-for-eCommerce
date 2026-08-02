"""The design's central guarantee, enforced structurally.

There must be no path from `decide` into `act` that skips `gate`. This walks
the COMPILED graph's own structure (not the source, except for the one check
that structure genuinely cannot express) and fails the build if such a path
ever appears — so the guarantee survives a future refactor by someone who
never reads the design doc.
"""
import pytest

from agent.harness.graph import build_graph
from tests.test_nodes import build_deps


@pytest.fixture
def graph(tmp_path):
    return build_graph(build_deps(tmp_path, []))


def edges_of(graph):
    """Returns {(source, target)} across both fixed and conditional edges."""
    drawn = graph.get_graph()
    return {(edge.source, edge.target) for edge in drawn.edges}


def test_act_exists(graph):
    assert any(target == "act" for _, target in edges_of(graph))


def test_every_edge_into_act_comes_from_gate(graph):
    """The load-bearing assertion. A stray `builder.add_edge("decide", "act")`
    (or an edge from any other node) added anywhere in graph.py must make
    this fail — it does not matter whether the new edge is conditional or
    fixed, since edges_of() flattens both into the same set of pairs."""
    sources = {source for source, target in edges_of(graph) if target == "act"}
    assert sources == {"gate"}, f"unguarded path into act from {sources - {'gate'}}"


def test_no_direct_edge_from_decide_to_act(graph):
    assert ("decide", "act") not in edges_of(graph)


def test_gate_is_reachable_only_from_decide(graph):
    """Guards the other side of the boundary: nothing may hand a proposal to
    the gate except decide itself (e.g. a stray shortcut from classify or
    retrieve straight into gate, bypassing the decision step)."""
    sources = {source for source, target in edges_of(graph) if target == "gate"}
    assert sources == {"decide"}


def test_act_returns_to_decide_not_to_a_tool_loop(graph):
    """act must hand control back to decide (so the next proposal is gated
    too) rather than looping to itself or straight to respond, which would
    let a second tool call run ungated."""
    targets = {target for source, target in edges_of(graph) if source == "act"}
    assert targets == {"decide"}


def test_no_prebuilt_tool_node_is_used():
    """create_react_agent and ToolNode execute the model's proposed call for
    you, which removes the boundary this design exists to enforce. This is a
    source-text check deliberately: the topology API above proves what EDGES
    exist, not what a node's own implementation does, so it cannot by itself
    rule out someone building `act` on top of one of these."""
    source = open("agent/harness/graph.py").read()
    assert "create_react_agent" not in source
    assert "ToolNode" not in source

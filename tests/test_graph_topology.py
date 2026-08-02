"""The design's central guarantee, enforced structurally.

There must be no path from `decide` into `act` that skips `gate`. This walks
the COMPILED graph's own structure (not the source, except for the one check
that structure genuinely cannot express) and fails the build if such a path
ever appears — so the guarantee survives a future refactor by someone who
never reads the design doc.
"""
import functools
import pathlib

import pytest

from agent.harness import nodes
from agent.harness.graph import NODE_NAMES, build_graph
from tests.test_nodes import build_deps

# Anchored to this test file's own location, not cwd — a source-text scan
# built on a cwd-relative path only works when pytest happens to be launched
# from the repo root.
HARNESS_DIR = pathlib.Path(__file__).resolve().parent.parent / "agent" / "harness"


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
    rule out someone building `act` on top of one of these.

    Scans every module under agent/harness/, not just graph.py: `act` is
    DEFINED in nodes.py, not graph.py, so a `ToolNode`-based rewrite of
    `nodes.act` would leave graph.py untouched and pass a graph.py-only scan
    while completely removing the boundary this test exists to guard."""
    for path in sorted(HARNESS_DIR.glob("*.py")):
        source = path.read_text()
        assert "create_react_agent" not in source, f"found in {path}"
        assert "ToolNode" not in source, f"found in {path}"


def test_node_names_match_the_registered_node_functions(graph):
    """NODE_NAMES must be a live inventory of the graph, not a list declared
    next to it and never checked. Without this, nothing would fail if a
    typo'd or copy-pasted `add_node` call registered a plausible-looking
    name for the wrong node (or dropped one, or added an extra one) — the
    edge-shape tests above only see names that exist, never whether the set
    of names matches what graph.py claims to have built."""
    node_names = set(graph.get_graph().nodes) - {"__start__", "__end__"}
    assert node_names == set(NODE_NAMES)


def test_every_node_name_is_bound_to_its_own_function(graph):
    """Goes one step further than the name-set check above, which cannot
    tell any two nodes apart if their registered functions were swapped —
    two correct names, wrong functions, and every test above still passes.
    Checked for "act" alone in an earlier round; widened to all eight after
    review noted that swapping, say, "gate" and "deny_feedback" in
    build_graph's registration tuple would pass a single-name check just as
    silently (an ALLOW verdict silently becoming a no-op, or worse, is what
    this guards against for every node, not only "act").

    Reaches into LangGraph's PregelNode/RunnableCallable internals
    (`.bound.func`, the functools.partial that build_graph wraps every node
    function in) because there is no public API for "what function does
    this node name actually run" — confirmed by hand against the installed
    langgraph==1.2.10. If a future langgraph upgrade changes this internal
    shape, this one test needs updating; the guarantee it protects does not
    change."""
    expected = {
        "classify": nodes.classify,
        "retrieve": nodes.retrieve,
        "decide": nodes.decide,
        "gate": nodes.gate_node,
        "act": nodes.act,
        "deny_feedback": nodes.deny_feedback,
        "respond": nodes.respond,
        "escalate": nodes.escalate,
    }
    assert set(expected) == set(NODE_NAMES), (
        "this test's own expected-function map has drifted from NODE_NAMES"
    )
    for name, expected_fn in expected.items():
        bound = graph.nodes[name].bound
        func = bound.func
        assert isinstance(func, functools.partial), (
            f"build_graph is expected to register every node via "
            f"functools.partial(function, deps=deps) — internals changed "
            f"(node {name!r})"
        )
        assert func.func is expected_fn, (
            f"node {name!r} is bound to {func.func!r}, expected {expected_fn!r}"
        )

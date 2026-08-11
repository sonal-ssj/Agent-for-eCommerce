"""Gradio web frontend for the order-support agent.

A second entry point alongside agent/cli.py, wired the same way: same
build_deps, same build_graph, no changes to the graph or harness. Purpose
is to make the gate's ALLOW/DENY verdicts and retrieval grounding visible
on screen, for interactive testing and demos.

Run:  python -m agent.gradio_app --customer CUST-01 --retriever hybrid

`run_turn` and `render_trace` below are plain functions with no Gradio
import in them or above them in this file, on purpose: they are the actual
logic and are unit-tested without ever importing gradio (see
tests/test_gradio_app.py). Everything from the `import gradio as gr` line
down is thin UI wiring around them.
"""
import argparse

from agent.cli import DEFAULT_MODEL
from agent.cli import build_deps as build_deps_for_ui
from agent.harness.graph import build_graph
from agent.observability.trace import SUMMARY_FIELDS


def run_turn(graph, config, deps, message: str) -> tuple[str, list[dict]]:
    """Runs one turn and returns (answer, this turn's new trace events).

    Mirrors agent/cli.py's per-turn loop (start_turn, then graph.invoke) but
    returns instead of printing, and never lets an exception from
    graph.invoke escape — a demo server should keep running even if one
    turn blows up, and whatever trace events were emitted before the
    failure are still worth showing rather than discarding.
    """
    deps.budget.start_turn()
    before = len(deps.tracer.events())
    try:
        state = graph.invoke({"messages": [{"role": "user", "content": message}]}, config)
        answer = state["answer"]
    except Exception:
        answer = "Something went wrong processing that request."
    return answer, deps.tracer.events()[before:]


def render_trace(events: list[dict]) -> str:
    """Markdown summary of new trace events, one bullet per event.

    Uses exactly the fields agent/observability/trace.py's SUMMARY_FIELDS
    already treats as summary-worthy for the console (verdict, rule_id,
    intents, retriever, tool, doc_id, reason) — no separate "important
    field" list invented here, just a friendlier layout for a chat UI.
    This is a demo surface, not a full dump: keep it readable, not
    exhaustive.
    """
    if not events:
        return "**turn**\n- (no trace events)"
    lines = ["**turn**"]
    for event in events:
        lines.append(f"- {_render_event(event)}")
    return "\n".join(lines)


def _render_event(event: dict) -> str:
    """Walks SUMMARY_FIELDS in order so this renderer can never drift onto a
    different idea of "important field" than the console's to_line() —
    every branch below formats one of those exact fields, none other."""
    node = event.get("node", "?")
    bits = []
    for key in SUMMARY_FIELDS:
        if key not in event:
            continue
        value = event[key]
        if key == "intents":
            top = ", ".join(f"{label}({score})" for label, score in value[:3])
            bits.append(f"intents: {top}" if top else "intents: none")
        elif key == "doc_id":
            first = value[0] if isinstance(value, list) else value
            if not first:
                if node == "respond":
                    bits.append("grounded in: (nothing)")
                continue
            scores = event.get("scores")
            score = scores[0] if isinstance(scores, list) and scores else None
            label = "grounded in" if node == "respond" else "top"
            bits.append(f"{label}: {first} ({score})" if score is not None else f"{label}: {first}")
        elif key == "rule_id":
            bits.append(f"rule: {value}")
        elif key == "tool":
            bits.append(f"tool: {value}")
        elif key == "reason":
            bits.append(f"reason: {value}")
        else:  # verdict, retriever -- shown as-is
            bits.append(str(value))

    summary = " · ".join(bits) if bits else "(no summary fields)"
    return f"`{node}` — {summary}"


import gradio as gr  # noqa: E402 -- intentionally below run_turn/render_trace, see module docstring.


def build_ui(graph, config, deps) -> gr.Blocks:
    """Constructs (but does not launch) the Blocks layout: a Chatbot on one
    side, an accumulating Markdown trace panel on the other, a textbox to
    submit turns. Kept separate from main() so it's testable without
    starting a server."""
    with gr.Blocks(title="Order Support Agent") as demo:
        gr.Markdown(
            f"### Order support agent\n"
            f"Ticket `{deps.session.ticket_id}` · customer `{deps.session.customer_id}`"
        )
        with gr.Row():
            chatbot = gr.Chatbot(label="Conversation", scale=2)
            trace_panel = gr.Markdown(value="_No turns yet._", label="Trace", elem_id="trace-panel")
        with gr.Row():
            message_box = gr.Textbox(
                label="Message", placeholder="Ask about your order...", scale=4, show_label=False,
            )
            submit_btn = gr.Button("Send", scale=1)

        def on_submit(message, history, trace_markdown):
            if not message or not message.strip():
                return history, trace_markdown, ""

            answer, events = run_turn(graph, config, deps, message)

            history = list(history or [])
            history.append({"role": "user", "content": message})
            history.append({"role": "assistant", "content": answer})

            new_trace = render_trace(events)
            if trace_markdown and trace_markdown != "_No turns yet._":
                trace_markdown = trace_markdown + "\n\n" + new_trace
            else:
                trace_markdown = new_trace

            return history, trace_markdown, ""

        submit_btn.click(
            on_submit,
            inputs=[message_box, chatbot, trace_panel],
            outputs=[chatbot, trace_panel, message_box],
        )
        message_box.submit(
            on_submit,
            inputs=[message_box, chatbot, trace_panel],
            outputs=[chatbot, trace_panel, message_box],
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Gradio web frontend for the order-support agent")
    parser.add_argument("--customer", default="CUST-01",
                        help="Customer ID from agent/data/fixtures/accounts.json")
    parser.add_argument("--retriever", default="hybrid", choices=["bm25", "vector", "hybrid"])
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="Provider-prefixed model string for llm_gateway, "
                             "e.g. anthropic/claude-sonnet-5, groq/llama-3.3-70b-versatile")
    parser.add_argument("--trace", default="traces/gradio-trace.jsonl",
                        help="Separate default from agent/cli.py's traces/trace.jsonl so running "
                             "both entry points at once doesn't interleave writes into one file.")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    # An unknown --customer raises ValueError inside build_deps_for_ui (via
    # open_session) and is allowed to propagate at startup here, same as
    # agent/cli.py -- no silent fallback.
    deps = build_deps_for_ui(args.customer, args.retriever, args.trace, args.model)
    graph = build_graph(deps)
    config = {"configurable": {"thread_id": deps.session.ticket_id}}

    demo = build_ui(graph, config, deps)
    demo.launch(server_port=args.port)


if __name__ == "__main__":
    main()

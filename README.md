# E-Commerce Order Support Agent

A multi-turn support agent for order status, delivery issues, refunds, and
subscription/account questions. A harness — not the model — decides which
tool calls actually execute: every proposed tool call crosses an explicit
permission gate before it can touch a customer's data, and an attempt to look
up another customer's order is refused, not silently allowed. Answers are
grounded in retrieved policy documents, and the agent says so plainly when
its knowledge base does not cover a question (e.g. international customs
fees — a deliberate gap in the corpus) instead of answering from general
knowledge.

## Prerequisites

- Python 3.11 or newer
- An API key for at least one LLM provider the gateway supports (Anthropic,
  Groq, OpenRouter, or a local Ollama install — see `llm_gateway.py`). The
  defaults below use Anthropic.

Nothing else. No Docker, no database, no vector-DB server. The `vector` and
`hybrid` retrievers embed the policy corpus in-process with
`sentence-transformers` and rank matches by cosine similarity in plain numpy
— there is no Chroma or other vector-DB service anywhere in this project. It
was removed during development after a dependency scan found an unpatched
pre-auth RCE in `chromadb` with no fixed version available; since the corpus
is only 8 in-memory documents, a plain cosine similarity does the same job
without the exposure.

## Setup

```bash
git clone <repo-url>
cd Agent-for-eCommerce
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then edit .env and set ANTHROPIC_API_KEY
```

Langfuse tracing is entirely optional and is **not** in `requirements.txt` —
the agent runs normally with zero Langfuse configuration. To turn tracing on,
set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env` and additionally
run `pip install langfuse langchain` (the LangChain-integration import
`langfuse.langchain.CallbackHandler` needs the full `langchain` package, not
just `langchain-core`, which is otherwise all this project depends on). Leave
both keys unset, or skip that extra install, and
`agent/observability/langfuse_handler.py` degrades to no callbacks — no
error, no warning — and the always-on audit trace under `traces/` is
unaffected either way.

## Run

Interactive, start here:

```bash
python -m agent.cli --customer CUST-01 --retriever hybrid
```

`--customer` must be an id present in `agent/data/fixtures/accounts.json`
(`CUST-01`, `CUST-02`, `CUST-03`, `CUST-99` in the shipped fixtures).

All five demo scenarios in sequence, including the live tool-call rejection
the assignment requires shown on screen (see `scripts/demo.py`'s docstring
for exactly which fixture ids make scenario 5 a real ownership violation,
not a made-up one):

```bash
PYTHONPATH=. python scripts/demo.py --retriever hybrid
```

(Same `PYTHONPATH=.` convention as the existing `scripts/calibrate_thresholds.py`
— scripts in this repo are run from the project root with the root on the
path, not installed as a package.)

Compare retrieval backends on the same question:

```bash
python -m agent.cli --retriever bm25
python -m agent.cli --retriever vector
```

Tests (no API key needed — the suite uses a fake provider, `tests/fake_llm.py`):

```bash
.venv/bin/pytest -v
```

## Project structure

| Path | Purpose |
|---|---|
| `agent/harness/graph.py` | Graph wiring — the only place edges are declared |
| `agent/harness/gate.py` | **The boundary.** Every proposed tool call is checked here |
| `agent/harness/ownership.py` | Ownership manifest; a tool absent from it is denied |
| `agent/harness/nodes.py` | classify · retrieve · decide · gate · act · deny_feedback · respond · escalate |
| `agent/harness/state.py` | `AgentState` (the graph's typed state) and `Deps` (injected dependencies) |
| `agent/tools/server.py` | MCP server (`mcp==2.0.0`'s `MCPServer`, stdio) |
| `agent/tools/client.py` | Dispatches to the MCP tools, filling harness-owned identity at call time |
| `agent/knowledge/` | Three retrievers (`bm25`, `vector`, `hybrid`) over 8 policy documents |
| `agent/memory/history.py` | Long-term ticket history: an always-injected header plus a scoped search tool |
| `agent/observability/trace.py` | Audit trace — one event, two renderers (console line + full JSONL) |
| `agent/observability/langfuse_handler.py` | Optional Langfuse callback wiring; degrades to `[]` if unconfigured |
| `agent/cli.py` | Interactive entry point |
| `scripts/demo.py` | The five graded demo scenarios, run end to end |
| `llm_gateway.py` | Provider-agnostic LLM call — one function, provider chosen by model string |
| `traces/` | Written at runtime; one JSONL line per step, one file per ticket |

## Why I built the harness this way

The two decisions the assignment specifically asks about:

**Ticket scoping.** Five labels — `order_status`, `delivery_issue`,
`refund_request`, `subscription_account`, `out_of_scope` — assigned as
*multiple* labels with independent confidences rather than one winner. Real
tickets are mixed: "it arrived late and I want my money back" is genuinely
both a delivery issue and a refund request, and forcing a single label means
misrouting exactly the tickets where that costs most. An explicit
`out_of_scope` label makes refusal a normal traceable outcome instead of a
failure mode.

**The permission boundary.** The gate (`agent/harness/gate.py`) reads an
*ownership manifest* (`agent/harness/ownership.py`) declaring, per tool,
whether ownership is resolved indirectly (`lookup_order` — look up who owns
the order), compared directly (`check_account_status`), or supplied by the
harness (`search_ticket_history`, which has no `customer_id` in the schema
the model ever sees). **A tool absent from the manifest is denied.** The
alternative — an `if/elif` chain — falls through to allow, so a tool nobody
wrote a branch for would run unchecked forever. Failing closed means a
missing entry breaks the feature, not the security. The gate also hands
`act` its own validated snapshot of the decision (`Decision.proposal`) rather
than letting `act` re-read the graph's mutable `state["proposal"]`, closing
a time-of-check/time-of-use gap between the gate's verdict and the tool
actually running.

`tests/test_graph_topology.py` walks the compiled graph and fails the build
if any path reaches `act` without crossing `gate`.

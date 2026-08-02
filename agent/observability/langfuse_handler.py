"""Langfuse carries LLM calls and trajectories for evaluation. Gate verdicts go
to the audit path in trace.py instead — an authorisation decision needs
durability and access control that an observability platform does not
provide.

Both the import and the construction are deliberately guarded. A fresh
checkout's pinned requirements.txt does not include `langfuse` at all (it is
an optional add-on, installed only by someone who wants tracing), so a plain
`import langfuse` at module load time would break every run for everyone who
hasn't installed it. Worse: langfuse's own LangChain callback integration
(`langfuse.langchain.CallbackHandler`) imports the separate `langchain`
package internally and raises `ModuleNotFoundError` if it is missing — this
project only depends on `langchain-core` + `langgraph`, never the umbrella
`langchain` package, so that failure is expected and must degrade the same
way a missing `langfuse` install does.

No exception raised while building the callback list is allowed to escape
this function: a broken Langfuse configuration (bad keys, unreachable host,
an incompatible SDK version, the missing-langchain case above) must fail as
"no tracing for this run", never as a crashed agent.
"""
import os


def build_callbacks() -> list:
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return []
    try:
        # langfuse >=3 reads LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY /
        # LANGFUSE_HOST from the environment itself (no constructor kwargs
        # for credentials) — they are already set by the check above, so
        # nothing further needs passing in.
        from langfuse.langchain import CallbackHandler
        return [CallbackHandler()]
    except Exception:
        return []

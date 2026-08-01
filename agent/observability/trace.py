import json
from pathlib import Path
from typing import Any

SUMMARY_FIELDS = ("verdict", "rule_id", "intents", "retriever", "tool", "doc_id", "reason")


class TraceEvent:
    """One rich record. The console renders a summary of it; disk keeps all of
    it. Two files at different verbosity drift apart and neither stays
    trustworthy (system-design.md §11.1)."""

    def __init__(self, ticket_id: str, node: str, **fields: Any) -> None:
        self.ticket_id = ticket_id
        self.node = node
        self.fields = fields

    def to_json(self) -> str:
        return json.dumps({"ticket_id": self.ticket_id, "node": self.node, **self.fields},
                          default=str)

    def to_line(self) -> str:
        summary = " · ".join(
            f"{key}={self.fields[key]}" for key in SUMMARY_FIELDS if key in self.fields
        )
        return f"{self.node:9} {summary}"[:199]


class Tracer:
    """The audit path. Gate verdicts and tool calls are audit events, not
    debugging aids — they go to a durable record regardless of whether an LLM
    observability platform is configured."""

    def __init__(self, path: str, echo: bool = True) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._echo = echo

    def emit(self, event: TraceEvent) -> None:
        with self._path.open("a") as handle:
            handle.write(event.to_json() + "\n")
        if self._echo:
            print(event.to_line())

    def events(self) -> list[dict]:
        if not self._path.exists():
            return []
        return [json.loads(line) for line in self._path.read_text().splitlines() if line]

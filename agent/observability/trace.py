import json
import sys
from pathlib import Path
from typing import Any

SUMMARY_FIELDS = ("verdict", "rule_id", "intents", "retriever", "tool", "doc_id", "reason")
NODE_WIDTH = 9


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
        # Node is truncated (not just padded) to a fixed width so an
        # unexpectedly long node name can never crowd the summary fields
        # (verdict/rule_id — the audit-relevant part) past the line cutoff.
        node = f"{self.node[:NODE_WIDTH]:{NODE_WIDTH}}"
        return f"{self.ticket_id} {node} {summary}"[:199]


class Tracer:
    """The audit path. Gate verdicts and tool calls are audit events, not
    debugging aids — they go to a durable record regardless of whether an LLM
    observability platform is configured.

    emit() never raises. On a serialisation or write failure it degrades:
    a bad field falls back to a `trace_error` record; a failed write warns
    to stderr and the event is lost from the durable record rather than
    taking the run down with it."""

    def __init__(self, path: str, echo: bool = True) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._echo = echo

    def emit(self, event: TraceEvent) -> None:
        # Guarantee: emit() never raises. On a write failure it warns to
        # stderr and the event is lost from the durable record -- it does
        # not take the run down with it. Every statement below is guarded
        # for that reason.
        #
        # `default=str` only covers values json.dumps can't natively encode;
        # it does not cover a value whose own __str__ raises, or a circular
        # reference. If serialisation fails for any reason, fall back to a
        # degraded but valid record that still names the ticket/node and
        # carries the failure itself, so the event is visible rather than
        # silently lost.
        try:
            line = event.to_json()
        except Exception as exc:
            line = json.dumps(
                {"ticket_id": event.ticket_id, "node": event.node, "trace_error": repr(exc)},
                default=str,
            )

        # The write itself can fail (permission error, full disk, a path
        # that has become a directory). Warn loudly rather than propagate:
        # losing the durable record costs debuggability, not correctness,
        # and a human watching the console should keep seeing events even
        # while the disk record is failing (see the echo block below, which
        # runs regardless of write outcome).
        try:
            with self._path.open("a") as handle:
                handle.write(line + "\n")
        except Exception as exc:
            print(f"Tracer: failed to write trace event to {self._path}: {exc!r}", file=sys.stderr)

        if self._echo:
            try:
                print(event.to_line())
            except Exception as exc:
                print(f"{event.node:{NODE_WIDTH}} <trace_error={exc!r}>")

    def events(self) -> list[dict]:
        if not self._path.exists():
            return []
        result = []
        for line_number, line in enumerate(self._path.read_text().splitlines(), start=1):
            if not line:
                continue
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError:
                # A process killed mid-emit leaves a truncated final line.
                # Skip it rather than raising (the run that died is the run
                # most worth reading back) but never silently: name the
                # line so a reader knows data was lost, not just missing.
                print(
                    f"Tracer: skipping malformed trace line {line_number} in {self._path}",
                    file=sys.stderr,
                )
        return result

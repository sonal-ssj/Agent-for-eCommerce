import json

from agent.observability.trace import Tracer, TraceEvent


def test_event_serialises_all_fields():
    event = TraceEvent(ticket_id="TKT-1", node="gate", verdict="DENY", rule_id="ownership")
    payload = json.loads(event.to_json())
    assert payload["ticket_id"] == "TKT-1"
    assert payload["node"] == "gate"
    assert payload["verdict"] == "DENY"
    assert payload["rule_id"] == "ownership"


def test_console_line_is_a_summary_not_the_whole_event(tmp_path):
    event = TraceEvent(
        ticket_id="TKT-1", node="gate", verdict="DENY", rule_id="ownership",
        prompt="a very long prompt " * 50,
    )
    line = event.to_line()
    assert "gate" in line
    assert "DENY" in line
    assert len(line) < 200
    assert "a very long prompt" not in line


def test_disk_keeps_what_the_console_hides(tmp_path):
    """Log once, render twice. Detail can be hidden at render time; it can
    never be recovered if it was never written."""
    path = tmp_path / "trace.jsonl"
    tracer = Tracer(str(path))
    tracer.emit(TraceEvent(ticket_id="TKT-1", node="decide", prompt="the full prompt text"))
    written = json.loads(path.read_text().strip())
    assert written["prompt"] == "the full prompt text"


def test_emits_one_line_per_event(tmp_path):
    path = tmp_path / "trace.jsonl"
    tracer = Tracer(str(path))
    for i in range(3):
        tracer.emit(TraceEvent(ticket_id="TKT-1", node="decide", step=i))
    assert len(path.read_text().strip().splitlines()) == 3


def test_events_are_readable_back(tmp_path):
    path = tmp_path / "trace.jsonl"
    tracer = Tracer(str(path))
    tracer.emit(TraceEvent(ticket_id="TKT-1", node="gate", verdict="ALLOW"))
    assert [e["verdict"] for e in tracer.events()] == ["ALLOW"]

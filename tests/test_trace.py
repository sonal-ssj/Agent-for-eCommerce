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


def test_events_skips_truncated_final_line(tmp_path, capsys):
    """A process killed mid-emit leaves a truncated final JSONL line. events()
    must not raise on it -- the run that died is the run most worth reading
    back -- but it must not silently drop it either."""
    path = tmp_path / "trace.jsonl"
    tracer = Tracer(str(path), echo=False)
    tracer.emit(TraceEvent(ticket_id="TKT-1", node="gate", verdict="ALLOW"))
    tracer.emit(TraceEvent(ticket_id="TKT-1", node="decide", verdict="DENY"))
    with path.open("a") as handle:
        handle.write('{"ticket_id": "TKT-1", "nod')  # deliberately truncated

    events = tracer.events()

    assert [e["verdict"] for e in events] == ["ALLOW", "DENY"]
    captured = capsys.readouterr()
    assert "3" in captured.err  # names the malformed line number


def test_emit_never_raises_on_circular_reference(tmp_path):
    """emit() is total: even a field that json can't ever serialise (a
    circular reference) must not crash the run it is auditing."""
    path = tmp_path / "trace.jsonl"
    tracer = Tracer(str(path), echo=False)
    circular: dict = {}
    circular["self"] = circular

    tracer.emit(TraceEvent(ticket_id="TKT-1", node="decide", payload=circular))

    events = tracer.events()
    assert len(events) == 1
    assert events[0]["ticket_id"] == "TKT-1"
    assert events[0]["node"] == "decide"
    assert "trace_error" in events[0]


def test_console_line_includes_ticket_id():
    """The line's whole job is answering 'who accessed whose order' --
    ticket_id is the key to that story."""
    event = TraceEvent(ticket_id="TKT-42", node="gate", verdict="ALLOW")
    line = event.to_line()
    assert "TKT-42" in line


def test_long_node_name_does_not_crowd_out_summary_fields():
    """Node is truncated, not just padded, so an unexpectedly long node name
    can't push verdict/rule_id past the line's length cutoff.

    The node name here is 250 characters -- long enough on its own to blow
    past the 199-char cutoff -- so a pad-only (no truncation) implementation
    would push verdict/rule_id off the end of the line entirely. This is
    verified: reverting `node[:NODE_WIDTH]` back to plain `node` in
    to_line() makes this test fail."""
    event = TraceEvent(
        ticket_id="TKT-1",
        node="n" * 250,
        verdict="DENY",
        rule_id="ownership",
    )
    line = event.to_line()
    assert len(line) < 200
    assert "DENY" in line
    assert "ownership" in line


def test_emit_survives_a_write_failure_and_still_echoes(tmp_path, capsys):
    """A write failure (permission error, full disk, or -- as reproduced
    here -- a path that has become a directory) must not raise out of
    emit(). The console echo must still happen so a human watching a live
    run keeps seeing events even while the disk record is failing."""
    tracer = Tracer(str(tmp_path))  # tmp_path is itself a directory
    tracer.emit(TraceEvent(ticket_id="TKT-1", node="gate", verdict="ALLOW"))

    captured = capsys.readouterr()
    assert "gate" in captured.out
    assert "ALLOW" in captured.out
    assert str(tmp_path) in captured.err  # names the path in the warning


def test_echo_false_produces_no_stdout(tmp_path, capsys):
    """Later tasks construct Tracer(..., echo=False) in every test fixture;
    that must actually suppress console output."""
    path = tmp_path / "trace.jsonl"
    tracer = Tracer(str(path), echo=False)
    tracer.emit(TraceEvent(ticket_id="TKT-1", node="gate", verdict="ALLOW"))
    captured = capsys.readouterr()
    assert captured.out == ""

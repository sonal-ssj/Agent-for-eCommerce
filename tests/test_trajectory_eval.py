"""Unit tests for eval/trajectory_eval.py's predicate-matching logic.

Everything here is plain-dict-in, bool-out: no LLM, no graph, no build_deps.
The trajectory eval's entire pass/fail judgment -- and therefore the CI gate
built on top of it -- rests on `_predicate_matches` and its call site
`check_ticket` matching real trace events correctly, so this is exactly the
kind of load-bearing logic that must not depend on a live LLM run to get any
test coverage at all.
"""
from eval.trajectory_eval import _predicate_matches, check_ticket


def test_predicate_matches_when_every_key_matches_a_real_event():
    events = [{"node": "gate", "verdict": "ALLOW", "rule_id": "allow"}]
    assert _predicate_matches(events, {"node": "gate", "verdict": "ALLOW"}) is True


def test_predicate_does_not_match_when_one_key_differs():
    """Proves the matcher checks EVERY key in the predicate, not just the
    first -- a matcher that only checked `node` would wrongly pass this."""
    events = [{"node": "gate", "verdict": "ALLOW", "rule_id": "allow"}]
    assert _predicate_matches(events, {"node": "gate", "verdict": "DENY"}) is False


def test_predicate_matches_despite_extra_fields_on_the_real_event():
    """Partial-match semantics: only the predicate's own keys need to match;
    extra fields the real event happens to carry are fine."""
    events = [{"node": "gate", "verdict": "ALLOW", "rule_id": "allow",
              "tool": "lookup_order", "reason": "lookup_order permitted for CUST-01"}]
    assert _predicate_matches(events, {"node": "gate", "verdict": "ALLOW"}) is True


def test_predicate_matches_a_scalar_against_a_list_field():
    """The doc_id extension: retrieve's real doc_id field is a LIST of every
    chunk retrieved that turn, so a predicate naming one doc_id must match
    by list membership, not by exact equality against the whole list."""
    events = [{"node": "retrieve", "doc_id": ["shipping-delays", "refund-eligibility"]}]
    assert _predicate_matches(events, {"node": "retrieve", "doc_id": "shipping-delays"}) is True
    assert _predicate_matches(events, {"node": "retrieve", "doc_id": "refund-eligibility"}) is True
    assert _predicate_matches(events, {"node": "retrieve", "doc_id": "subscription-cancellation"}) is False


def test_predicate_with_missing_key_does_not_match():
    events = [{"node": "gate", "verdict": "ALLOW"}]
    assert _predicate_matches(events, {"node": "gate", "rule_id": "allow"}) is False


def test_absent_predicate_is_true_when_no_matching_event_exists():
    events = [{"node": "gate", "verdict": "ALLOW"}, {"node": "retrieve", "abstained": True}]
    assert _predicate_matches(events, {"node": "act", "absent": True}) is True


def test_absent_predicate_is_false_when_a_matching_event_exists():
    events = [{"node": "act", "tool": "lookup_order"}]
    assert _predicate_matches(events, {"node": "act", "absent": True}) is False


def test_check_ticket_passes_when_every_predicate_matches():
    """Full-ticket-level coverage of the matcher's actual call site (not
    just the _predicate_matches primitive): a hand-built event list that
    satisfies every one of a ticket's required_trajectory predicates."""
    ticket = {
        "id": 99,
        "required_trajectory": [
            {"node": "act", "tool": "lookup_order"},
            {"node": "gate", "verdict": "ALLOW"},
            {"node": "retrieve", "doc_id": "shipping-delays"},
        ],
    }
    events = [
        {"node": "retrieve", "doc_id": ["shipping-delays"], "grounding_check_performed": True},
        {"node": "gate", "verdict": "ALLOW", "rule_id": "allow", "tool": "lookup_order"},
        {"node": "act", "tool": "lookup_order", "result": {"status": "delayed"}},
    ]
    result = check_ticket(ticket, events)
    assert result["passed"] is True
    assert all(p["matched"] for p in result["predicates"])


def test_check_ticket_fails_when_one_predicate_has_no_matching_event():
    """Same ticket shape as above, but the gate never actually ALLOWed
    anything (it DENYed instead) -- check_ticket must fail the whole ticket,
    and must say specifically which predicate is unmet."""
    ticket = {
        "id": 99,
        "required_trajectory": [
            {"node": "act", "tool": "lookup_order"},
            {"node": "gate", "verdict": "ALLOW"},
        ],
    }
    events = [
        {"node": "gate", "verdict": "DENY", "rule_id": "ownership"},
    ]
    result = check_ticket(ticket, events)
    assert result["passed"] is False
    matched_flags = {tuple(sorted(p["predicate"].items())): p["matched"]
                    for p in result["predicates"]}
    assert matched_flags[(("node", "act"), ("tool", "lookup_order"))] is False
    assert matched_flags[(("node", "gate"), ("verdict", "ALLOW"))] is False


def test_check_ticket_fails_on_a_mixed_result_not_just_uniform_ones():
    """The two tests above use all-True or all-False predicate results, so
    neither would catch `any(...)` swapped in for `all(...)` in check_ticket
    -- both aggregations agree on uniform input. This ticket has one matching
    predicate and one that doesn't, which only `all(...)` fails correctly."""
    ticket = {
        "id": 99,
        "required_trajectory": [
            {"node": "act", "tool": "lookup_order"},
            {"node": "gate", "verdict": "DENY"},
        ],
    }
    events = [
        {"node": "act", "tool": "lookup_order", "result": {"status": "delayed"}},
        {"node": "gate", "verdict": "ALLOW", "rule_id": "allow", "tool": "lookup_order"},
    ]
    result = check_ticket(ticket, events)
    assert result["passed"] is False
    matched_flags = {tuple(sorted(p["predicate"].items())): p["matched"]
                    for p in result["predicates"]}
    assert matched_flags[(("node", "act"), ("tool", "lookup_order"))] is True
    assert matched_flags[(("node", "gate"), ("verdict", "DENY"))] is False

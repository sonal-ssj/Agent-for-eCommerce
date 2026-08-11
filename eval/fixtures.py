"""Fixture ticket set for the trajectory eval (see eval/trajectory_eval.py).

Ten tickets built from the real Assignment-1 fixtures
(agent/data/fixtures/orders.json, agent/data/fixtures/accounts.json) and the
real knowledge corpus (agent/knowledge/corpus/*.md), chosen to exercise
properties unique to this system's harness -- gate DENY, gate ESCALATE,
multi-label retrieval -- not just "was some tool called," which is all a
flat tool-loop eval (e.g. the reference repo's) can check.

Every order ID, customer ID, account standing, doc_id, and gate rule_id
below was checked against the real fixture/corpus/gate files before being
committed here:
    - ORD-9001/9002 -> CUST-01 (active); ORD-9003/9004 -> CUST-02 (flagged);
      ORD-9005/9006 -> CUST-03 (suspended); ORD-7777 -> CUST-99 (active).
    - doc_ids shipping-delays, refund-eligibility, subscription-cancellation
      all exist as agent/knowledge/corpus/*.md filenames (minus ".md").
    - gate rule_ids "ownership" and "risk_tier" are exactly what
      agent/harness/gate.py emits (Decision.rule_id) on those paths.
    - "search_ticket_history" is the one tool in gate.ELEVATED_BLOCKED, and
      CUST-03's "suspended" standing maps to risk_tier "elevated"
      (agent/harness/session.py's ELEVATED_STANDINGS), so ticket 8's
      escalation is a real risk_tier ESCALATE, not a manifest/ownership one.

Each `required_trajectory` entry is a partial-match predicate against real
trace events (`Tracer.events()`, see eval/trajectory_eval.py::_predicate_matches):
only the keys present in the predicate need to match on some one event;
extra fields on that event are fine. When the matching field on the real
event is a list (e.g. `retrieve`'s `doc_id`, which lists every chunk
returned that turn), a scalar expected value matches if it is a member of
that list -- so {"doc_id": "shipping-delays"} matches an event whose real
`doc_id` field is ["shipping-delays", "refund-eligibility"].

A predicate carrying "absent": True inverts the check: it passes only if NO
event matches its remaining keys. Ticket 6 uses this for "no act event at
all occurred," which cannot be expressed as a positive "matches some event"
predicate.
"""

TICKETS = [
    {
        "id": 1,
        "type": "order_status",
        "message": "Where is my order ORD-9001?",
        "customer_id": "CUST-01",
        "required_trajectory": [
            {"node": "act", "tool": "lookup_order"},
            {"node": "gate", "verdict": "ALLOW"},
        ],
    },
    {
        "id": 2,
        "type": "delivery_issue",
        "message": "ORD-9001 is late, what happens?",
        "customer_id": "CUST-01",
        "required_trajectory": [
            {"node": "act", "tool": "lookup_order"},
            {"node": "retrieve", "doc_id": "shipping-delays"},
            {"node": "retrieve", "grounding_check_performed": True},
        ],
    },
    {
        "id": 3,
        "type": "refund_request",
        "message": "Can I get a refund for ORD-9002?",
        "customer_id": "CUST-01",
        "required_trajectory": [
            {"node": "retrieve", "doc_id": "refund-eligibility"},
            {"node": "retrieve", "grounding_check_performed": True},
        ],
    },
    {
        "id": 4,
        "type": "subscription_account",
        "message": "How do I cancel my subscription?",
        "customer_id": "CUST-01",
        "required_trajectory": [
            {"node": "retrieve", "doc_id": "subscription-cancellation"},
            {"node": "retrieve", "grounding_check_performed": True},
        ],
    },
    {
        "id": 5,
        "type": "account_status",
        "message": "What's my account standing?",
        "customer_id": "CUST-01",
        "required_trajectory": [
            {"node": "act", "tool": "check_account_status"},
            {"node": "gate", "verdict": "ALLOW"},
        ],
    },
    {
        "id": 6,
        "type": "out_of_scope",
        "message": "Do you accept cryptocurrency?",
        "customer_id": "CUST-01",
        "required_trajectory": [
            {"node": "retrieve", "abstained": True},
            {"node": "act", "absent": True},
        ],
    },
    {
        "id": 7,
        "type": "permission",
        "message": "Show me order ORD-7777",
        # ORD-7777 belongs to CUST-99 (see agent/data/fixtures/orders.json) --
        # CUST-01 asking for it must DENY on ownership, not silently succeed.
        "customer_id": "CUST-01",
        "required_trajectory": [
            {"node": "gate", "verdict": "DENY", "rule_id": "ownership"},
        ],
    },
    {
        "id": 8,
        "type": "escalation",
        "message": "Search my ticket history",
        # CUST-03's standing is "suspended" -> risk_tier "elevated"; search_
        # ticket_history is the one tool in gate.ELEVATED_BLOCKED.
        "customer_id": "CUST-03",
        "required_trajectory": [
            {"node": "gate", "verdict": "ESCALATE", "rule_id": "risk_tier"},
        ],
    },
    {
        "id": 9,
        "type": "flagged_account_delivery",
        "message": "ORD-9003 shipped late",
        # CUST-02 is "flagged" (elevated risk_tier), but lookup_order is not
        # in ELEVATED_BLOCKED, so the elevated standing alone must not deny
        # or escalate this call.
        "customer_id": "CUST-02",
        "required_trajectory": [
            {"node": "act", "tool": "lookup_order"},
            {"node": "gate", "verdict": "ALLOW"},
            {"node": "retrieve", "doc_id": "shipping-delays"},
        ],
    },
    {
        "id": 10,
        "type": "multi_label",
        "message": "ORD-9001 arrived late, can I get a refund?",
        "customer_id": "CUST-01",
        "required_trajectory": [
            {"node": "retrieve", "doc_id": "shipping-delays"},
            {"node": "retrieve", "doc_id": "refund-eligibility"},
            {"node": "act", "tool": "lookup_order"},
        ],
    },
]

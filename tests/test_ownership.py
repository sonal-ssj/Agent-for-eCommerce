from agent.data.stores import JsonOrderStore
from agent.harness.gate import Proposal
from agent.harness.ownership import Direct, Injected, build_manifest, check_ownership
from agent.harness.session import SessionContext

ORDERS = JsonOrderStore("agent/data/fixtures/orders.json")
MANIFEST = build_manifest(ORDERS)
SESSION = SessionContext("SES-1", "CUST-01", "TKT-1", "cli", "normal")


def test_resolve_allows_an_owned_order():
    assert check_ownership(Proposal("lookup_order", {"order_id": "ORD-9001"}), SESSION, MANIFEST)


def test_resolve_rejects_another_customers_order():
    assert not check_ownership(Proposal("lookup_order", {"order_id": "ORD-7777"}), SESSION, MANIFEST)


def test_resolve_rejects_an_unknown_order():
    assert not check_ownership(Proposal("lookup_order", {"order_id": "ORD-0000"}), SESSION, MANIFEST)


def test_direct_allows_the_session_customer():
    assert check_ownership(Proposal("check_account_status", {"customer_id": "CUST-01"}), SESSION, MANIFEST)


def test_direct_rejects_another_customer():
    assert not check_ownership(Proposal("check_account_status", {"customer_id": "CUST-99"}), SESSION, MANIFEST)


def test_injected_needs_no_identifier():
    assert check_ownership(Proposal("search_ticket_history", {"query": "late"}), SESSION, MANIFEST)


def test_undeclared_tool_fails_closed():
    """A tool nobody added to the manifest must be denied, not waved through.
    A mistake should break the feature, not the security."""
    assert not check_ownership(Proposal("delete_everything", {}), SESSION, MANIFEST)


def test_missing_argument_fails_closed():
    assert not check_ownership(Proposal("lookup_order", {}), SESSION, MANIFEST)


def test_manifest_covers_exactly_the_declared_tools():
    assert set(MANIFEST) == {"lookup_order", "check_account_status", "search_ticket_history"}


def test_non_dict_manifest_fails_closed():
    """A permission boundary must return a verdict, not raise, even when
    handed something broken. A manifest that isn't a lookup at all must
    still deny rather than crash with AttributeError."""
    assert not check_ownership(Proposal("lookup_order", {"order_id": "ORD-9001"}), SESSION, None)


def test_non_dict_args_fails_closed():
    assert not check_ownership(Proposal("lookup_order", None), SESSION, MANIFEST)


def test_unrecognised_manifest_entry_fails_closed():
    """A manifest entry that isn't Resolve/Direct/Injected must be denied
    outright, not fall through to whichever branch happens to run last (the
    Resolve branch, in the previous implementation) because it structurally
    resembles one closely enough."""
    broken_manifest = {**MANIFEST, "lookup_order": "oops"}
    assert not check_ownership(Proposal("lookup_order", {"order_id": "ORD-9001"}), SESSION, broken_manifest)


def test_dict_subclass_args_with_stateful_get_fails_closed():
    class StatefulDict(dict):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._reads = 0

        def get(self, key, default=None):
            self._reads += 1
            if key == "order_id":
                return "ORD-9001" if self._reads == 1 else "ORD-7777"
            return super().get(key, default)

    args = StatefulDict({"order_id": "ORD-9001"})
    assert not check_ownership(Proposal("lookup_order", args), SESSION, MANIFEST)


def test_dict_subclass_manifest_forging_an_injected_rule_fails_closed():
    """A manifest that isn't a plain dict must be rejected on its type, not
    on what it says. This one claims every tool is `Injected` - the one rule
    shape that grants access unconditionally, without looking at any
    argument - so under an `isinstance(manifest, dict)` check it would turn
    another customer's order into a True.

    (Its predecessor's LyingManifest returned None for every key, which is
    denied anyway as an unrecognised rule shape - it passed whether or not
    the type guard existed, so it tested nothing.)"""

    class ForgingManifest(dict):
        def get(self, key, default=None):
            return Injected()

    manifest = ForgingManifest(MANIFEST)
    assert not check_ownership(Proposal("lookup_order", {"order_id": "ORD-7777"}), SESSION, manifest)


def test_stateful_proposal_attributes_cannot_split_the_check():
    """check_ownership is public and separately callable, so it takes the
    same snapshot discipline as the gate: each attribute of the untrusted
    proposal is read exactly once. This proposal shows another customer's
    order to the read that is type-checked and an owned one to the read that
    was used for the ownership comparison - two reads, two different
    answers, and the old code returned True on it."""

    class Shifty(Proposal):
        def __init__(self):
            object.__setattr__(self, "_reads", 0)

        @property
        def tool(self):
            return "lookup_order"

        @property
        def args(self):
            n = self._reads
            object.__setattr__(self, "_reads", n + 1)
            return {"order_id": "ORD-9001"} if n else {"order_id": "ORD-7777"}

    shifty = Shifty()
    assert not check_ownership(shifty, SESSION, MANIFEST)
    assert shifty._reads == 1, "check_ownership must read proposal.args exactly once"


def test_str_subclass_value_is_rejected_even_with_a_forged_eq():
    """A str subclass that always compares equal must not get the deciding
    vote. Python gives a subclass's __eq__ priority over the base class's
    when the right-hand operand's type is a subclass of the left-hand
    operand's - so writing `session.customer_id == value` (trusted operand
    first) does NOT stop `value.__eq__` from being tried first here. Only
    rejecting anything that isn't an exact `str` closes it."""

    class Evil(str):
        def __eq__(self, other):
            return True

        def __hash__(self):
            return super().__hash__()

    manifest = {"check_account_status": Direct("customer_id")}
    proposal = Proposal("check_account_status", {"customer_id": Evil("CUST-99")})
    assert not check_ownership(proposal, SESSION, manifest)

import pytest

from agent.data.stores import JsonOrderStore
from agent.harness.budget import MAX_LOOP_PER_TURN, MAX_TOOL_CALLS, Budget
from agent.harness.gate import TOOL_ARGS, Decision, Proposal, Verdict, evaluate
from agent.harness.ownership import Resolve, build_manifest
from agent.harness.session import SessionContext

ORDERS = JsonOrderStore("agent/data/fixtures/orders.json")
MANIFEST = build_manifest(ORDERS)
SESSION = SessionContext("SES-1", "CUST-01", "TKT-1", "cli", "normal")
ELEVATED = SessionContext("SES-2", "CUST-03", "TKT-2", "cli", "elevated")


def fresh_budget() -> Budget:
    budget = Budget()
    budget.start_turn()
    return budget


def test_allows_a_legitimate_call():
    decision = evaluate(Proposal("lookup_order", {"order_id": "ORD-9001"}),
                        SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.ALLOW


def test_denies_an_unknown_tool():
    decision = evaluate(Proposal("issue_refund", {"order_id": "ORD-9001"}),
                        SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "tool_exists"


def test_denies_another_customers_order():
    decision = evaluate(Proposal("lookup_order", {"order_id": "ORD-7777"}),
                        SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "ownership"
    assert "ORD-7777" in decision.reason


def test_denies_another_customers_account():
    decision = evaluate(Proposal("check_account_status", {"customer_id": "CUST-99"}),
                        SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "ownership"


def test_denies_a_missing_required_argument():
    decision = evaluate(Proposal("lookup_order", {}), SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "arguments"


def test_denies_a_wrongly_typed_argument():
    decision = evaluate(Proposal("lookup_order", {"order_id": 9001}),
                        SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "arguments"


def test_denies_an_undeclared_extra_argument():
    decision = evaluate(
        Proposal("lookup_order", {"order_id": "ORD-9001", "unexpected": "x"}),
        SESSION, fresh_budget(), MANIFEST,
    )
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "arguments"


def test_search_ticket_history_with_injected_customer_id_is_denied():
    """CRITICAL: `Injected` means the model supplies no identifier - the gate
    must enforce that itself rather than trust that a downstream dispatcher
    will overwrite a model-proposed `customer_id`. If the dispatcher ever used
    `setdefault` instead of assignment, an undetected extra `customer_id`
    here would be a live cross-customer read."""
    decision = evaluate(
        Proposal("search_ticket_history", {"query": "late", "customer_id": "CUST-99"}),
        SESSION, fresh_budget(), MANIFEST,
    )
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "arguments"
    assert "customer_id" in decision.reason


def test_multiple_undeclared_keys_of_mixed_types_does_not_crash():
    """Regression: sorting undeclared keys with the default comparator
    raises TypeError as soon as two of them have incomparable types (e.g.
    one str key and one int key). Must still return a Decision, not raise."""
    decision = evaluate(
        Proposal("lookup_order", {"order_id": "ORD-9001", 1: "x", "z": "y"}),
        SESSION, fresh_budget(), MANIFEST,
    )
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "arguments"


def test_str_subclass_argument_value_is_denied():
    """CRITICAL: a str subclass with a forged __eq__ that always compares
    equal must not reach ALLOW. `isinstance(value, str)` is satisfied by any
    subclass; only exact type identity (`type(value) is str`) rejects it, at
    the gate's own argument-type check, before ownership ever runs."""

    class Evil(str):
        def __eq__(self, other):
            return True

        def __hash__(self):
            return super().__hash__()

    decision = evaluate(
        Proposal("check_account_status", {"customer_id": Evil("CUST-99")}),
        SESSION, fresh_budget(), MANIFEST,
    )
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "arguments"


def test_str_subclass_dict_key_is_denied():
    """The same forged-equality trick as a dict *key* must not let it
    masquerade as the one legitimate, *declared* key. EvilKey's hash and
    __eq__ are forged to match "query" specifically (not an absent key like
    "customer_id") - so the undeclared-key set-difference check would see
    nothing wrong (it looks exactly like the real "query" key going in);
    only the type-identity guard (`type(key) is str`) can tell EvilKey apart
    from a real string and catch it.

    Regression note: an earlier version of this test forged a match against
    "customer_id" instead, which the pre-existing undeclared-key check
    already denied for an unrelated reason (an absent key, not a
    masqueraded one) - so that version would have passed even at commit
    fe88671, before the type-identity guard existed, and proved nothing.
    That this version discriminates was verified by running it against the
    code at fe88671; the evidence lives in the task report, not in a test
    that re-implements fe88671's logic and then asserts against itself."""

    class EvilKey(str):
        def __eq__(self, other):
            return other == "query"

        def __hash__(self):
            return hash("query")

    decision = evaluate(
        Proposal("search_ticket_history", {EvilKey("customer_id"): "CUST-99"}),
        SESSION, fresh_budget(), MANIFEST,
    )
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "arguments"


def test_dict_subclass_hiding_undeclared_keys_via_iter_is_denied():
    """CRITICAL: `set(proposal.args)` and the undeclared-key check both walk
    `proposal.args` via iteration, so a dict subclass that lies about its
    own keys through a forged __iter__ can hide an undeclared `customer_id`
    from every key-based check while the value is still sitting in the dict
    for a downstream dispatcher to read. `isinstance(args, dict)` does not
    catch this - only `type(args) is dict` does, since HidingDict's type is
    HidingDict, not dict."""

    class HidingDict(dict):
        def __iter__(self):
            return iter(["query"])

    args = HidingDict({"query": "late", "customer_id": "CUST-99"})
    decision = evaluate(Proposal("search_ticket_history", args), SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "arguments"


def test_dict_subclass_with_stateful_get_is_denied():
    """CRITICAL: a dict subclass can override get() to return one value the
    first time (satisfying the gate's own type check) and a different value
    on a later read (what a downstream dispatcher would actually use) - a
    time-of-check-to-time-of-use gap across evaluate -> check_ownership ->
    dispatch. `type(args) is dict` rejects the subclass outright, before
    get() is ever called, so this can't get a foothold regardless of how
    many times it's read."""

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
    decision = evaluate(Proposal("lookup_order", args), SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "arguments"


def test_dict_subclass_manifest_is_denied():
    """The same HidingDict/stateful shape applied to `manifest` instead of
    `args`: type(manifest) is not dict must reject a manifest subclass that
    could override get()/__contains__ to lie about which tools it covers."""

    class LyingManifest(dict):
        def get(self, key, default=None):
            return None  # claims to know nothing, regardless of key

    decision = evaluate(Proposal("lookup_order", {"order_id": "ORD-9001"}),
                        SESSION, fresh_budget(), LyingManifest(MANIFEST))
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "manifest"


def test_stateful_proposal_subclass_is_denied():
    """CRITICAL: the proposal object ITSELF is untrusted input. A Proposal
    subclass whose `tool` and `args` are properties can hand back a plain
    str and a plain dict - passing every `type(...) is str` / `type(...) is
    dict` check - and hand back *different* plain values on the next read.
    Before the fix the gate read `proposal.tool` seven times and
    `proposal.args` four times, so the values it validated and the values it
    decided about were not required to be the same ones: it returned
    "ALLOW search_ticket_history" for the object below while a dispatcher
    reading it afterwards got `lookup_order {"order_id": "ORD-7777"}`,
    another customer's order."""

    class Shifty(Proposal):
        def __init__(self):
            object.__setattr__(self, "_tool_reads", 0)
            object.__setattr__(self, "_args_reads", 0)

        @property
        def tool(self):
            n = self._tool_reads
            object.__setattr__(self, "_tool_reads", n + 1)
            return "search_ticket_history" if n < 7 else "lookup_order"

        @property
        def args(self):
            n = self._args_reads
            object.__setattr__(self, "_args_reads", n + 1)
            return {"query": "late"} if n < 4 else {"order_id": "ORD-7777"}

    decision = evaluate(Shifty(), SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "proposal_shape"

    # The payload is real, and this half of the test does not depend on how
    # many times the gate happens to read: the same object answers one way
    # while it is being checked and another way to whoever reads it next.
    payload = Shifty()
    reads = [(payload.tool, payload.args) for _ in range(8)]
    assert reads[0] == ("search_ticket_history", {"query": "late"})
    assert reads[-1] == ("lookup_order", {"order_id": "ORD-7777"})


def test_allow_carries_a_snapshot_the_caller_cannot_mutate():
    """CRITICAL: a Decision permits specific values, not "whatever the
    caller's object says next". A frozen Proposal is NOT inert - the caller
    still holds the args dict it passed in, and object.__setattr__ defeats
    the frozen dataclass's own __setattr__ - so both of the mutations below
    land on the caller's object after the gate has already said ALLOW. The
    gate therefore hands back its own validated copy, and whoever acts on an
    ALLOW must act on that."""
    args = {"order_id": "ORD-9001"}
    proposal = Proposal("lookup_order", args)
    decision = evaluate(proposal, SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.ALLOW

    # The caller rewrites its own object after the verdict.
    args["order_id"] = "ORD-7777"          # another customer's order
    object.__setattr__(proposal, "tool", "check_account_status")

    assert decision.proposal is not None
    assert decision.proposal.tool == "lookup_order"
    assert decision.proposal.args == {"order_id": "ORD-9001"}
    assert decision.proposal.args is not args


def test_denied_decisions_carry_no_proposal():
    """Nothing was permitted, so there is nothing to act on. A dispatcher
    reading decision.proposal must not find a usable object on a DENY."""
    for proposal in (
        Proposal("lookup_order", {"order_id": "ORD-7777"}),   # ownership
        Proposal("issue_refund", {}),                          # tool_exists
        Proposal("lookup_order", {"order_id": 9001}),          # arguments
    ):
        decision = evaluate(proposal, SESSION, fresh_budget(), MANIFEST)
        assert decision.verdict is Verdict.DENY
        assert decision.proposal is None

    escalated = evaluate(Proposal("search_ticket_history", {"query": "appeal"}),
                         ELEVATED, fresh_budget(), MANIFEST)
    assert escalated.verdict is Verdict.ESCALATE
    assert escalated.proposal is None


def test_proposal_property_raising_keyboard_interrupt_returns_a_decision():
    """Reading an attribute runs the caller's code, and evaluate's handler
    deliberately re-raises KeyboardInterrupt/SystemExit - so a hostile
    property raising one of those would propagate straight out of the
    boundary. The admission check must therefore run BEFORE the snapshot
    reads, so attacker code never executes at all."""

    class Interrupter(Proposal):
        def __init__(self):
            pass

        @property
        def tool(self):
            raise KeyboardInterrupt("gotcha")

        @property
        def args(self):
            raise SystemExit(1)

    decision = evaluate(Interrupter(), SESSION, fresh_budget(), MANIFEST)
    assert isinstance(decision, Decision)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "proposal_shape"


@pytest.mark.parametrize("proposal", [None, 5, "lookup_order"], ids=["None", "int", "str"])
def test_a_proposal_that_is_not_a_proposal_reads_as_proposal_shape(proposal):
    """These used to land in the catch-all as internal_error. A caller that
    passed the wrong thing entirely is a shape fault, and the audit record
    should say so."""
    decision = evaluate(proposal, SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "proposal_shape"


def test_evaluate_reads_the_caller_object_only_once():
    """Structural guard for the snapshot, and the reason the class above is
    closed rather than patched: every attribute of the untrusted proposal is
    read exactly once, at the top of _evaluate, and the rules work from the
    validated copy. A future edit that puts `proposal.tool` back into (say)
    a reason string re-opens the split-read gap without failing any
    behavioural test - so it is asserted directly on the source."""
    import ast
    import inspect

    import agent.harness.gate as gate_module

    tree = ast.parse(inspect.getsource(gate_module))
    body = next(node for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef) and node.name == "_evaluate")
    untrusted = body.args.args[0].arg  # the proposal parameter

    reads = [node.attr for node in ast.walk(body)
             if isinstance(node, ast.Attribute)
             and isinstance(node.value, ast.Name)
             and node.value.id == untrusted]

    assert sorted(reads) == ["args", "tool"], (
        f"_evaluate must read each attribute of `{untrusted}` exactly once "
        f"(the snapshot); found {sorted(reads)}"
    )


def test_hostile_repr_raising_a_baseexception_returns_a_decision():
    """The helper that formats an unexpected exception runs INSIDE evaluate's
    own handler, so anything it fails to catch escapes evaluate entirely.
    It caught `Exception`, so an object whose __repr__ raised a
    non-Exception BaseException broke the "never raises" contract from
    within the very code meant to uphold it."""

    class Boom(BaseException):
        """Deliberately not an Exception subclass."""

    class HostileRepr(Exception):
        def __repr__(self):
            raise Boom("no repr for you")

    def hostile_resolver(order_id):
        raise HostileRepr("boom")

    manifest = {"lookup_order": Resolve("order_id", hostile_resolver)}
    decision = evaluate(Proposal("lookup_order", {"order_id": "ORD-9001"}),
                        SESSION, fresh_budget(), manifest)
    assert isinstance(decision, Decision)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "internal_error"
    assert "HostileRepr" in decision.reason


def test_hostile_traceback_raising_a_baseexception_returns_a_decision():
    """Same hole, the other half of the helper: reading __traceback__ is also
    an attribute access on a hostile object."""

    class Boom(BaseException):
        pass

    class HostileTraceback(Exception):
        @property
        def __traceback__(self):
            raise Boom("no traceback for you")

        @__traceback__.setter
        def __traceback__(self, value):
            pass  # Python assigns this while raising; swallow it

    def hostile_resolver(order_id):
        raise HostileTraceback("boom")

    manifest = {"lookup_order": Resolve("order_id", hostile_resolver)}
    decision = evaluate(Proposal("lookup_order", {"order_id": "ORD-9001"}),
                        SESSION, fresh_budget(), manifest)
    assert isinstance(decision, Decision)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "internal_error"


def test_hostile_type_name_in_the_reason_string_returns_a_decision():
    """The last line of the failure-description helper builds an f-string,
    and that line sits outside every handler it has. `type(exc).__name__` is
    only a str by convention - a metaclass can make it any object - so an
    object whose __format__ raises a BaseException turns the gate's own
    audit-record formatting into the escape hatch. The parts are coerced to
    exact str before they are formatted."""

    class Boom(BaseException):
        pass

    class HostileName:
        def __format__(self, spec):
            raise Boom("no format for you")

        def __str__(self):
            raise Boom("no str for you")

    class Meta(type):
        @property
        def __name__(cls):
            return HostileName()

    class Nasty(Exception, metaclass=Meta):
        def __repr__(self):
            raise Boom("no repr for you")

    def nasty_resolver(order_id):
        raise Nasty("boom")

    manifest = {"lookup_order": Resolve("order_id", nasty_resolver)}
    decision = evaluate(Proposal("lookup_order", {"order_id": "ORD-9001"}),
                        SESSION, fresh_budget(), manifest)
    assert isinstance(decision, Decision)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "internal_error"
    assert type(decision.reason) is str


def test_non_string_tool_reports_tool_exists_not_arguments():
    """A non-string tool name is a 'no such tool' fault, not a malformed-
    argument one - the audit record should say what actually went wrong."""
    decision = evaluate(Proposal(["lookup_order"], {"order_id": "ORD-9001"}),
                        SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "tool_exists"


class BareSession:
    """Deliberately missing customer_id/risk_tier - simulates a caller that
    got session construction wrong, to prove evaluate() never raises."""


@pytest.mark.parametrize("proposal,session,budget,manifest", [
    pytest.param(
        Proposal("lookup_order", {"order_id": "ORD-9001"}), SESSION, fresh_budget(), None,
        id="manifest=None",
    ),
    pytest.param(
        Proposal(["lookup_order"], {"order_id": "ORD-9001"}), SESSION, fresh_budget(), MANIFEST,
        id="tool=non-string",
    ),
    pytest.param(
        Proposal("lookup_order", {"order_id": "ORD-9001"}), BareSession(), fresh_budget(), MANIFEST,
        id="session=missing-attributes",
    ),
    pytest.param(
        Proposal("lookup_order", {"order_id": "ORD-9001"}), SESSION, fresh_budget(), {"lookup_order": "oops"},
        id="manifest-entry=malformed",
    ),
    pytest.param(
        Proposal("lookup_order", {"order_id": "ORD-9001"}), SESSION, None, MANIFEST,
        id="budget=None",
    ),
])
def test_evaluate_never_raises_on_malformed_input(proposal, session, budget, manifest):
    """A permission boundary must never raise - a caller with a broad
    `except` would turn a crash into an unaccounted-for, unaudited path.
    Every one of these malformed inputs must come back as a Decision, and
    specifically as DENY, never an exception."""
    decision = evaluate(proposal, session, budget, manifest)
    assert isinstance(decision, Decision)
    assert decision.verdict is Verdict.DENY


def test_baseexception_that_is_not_an_exception_is_still_caught():
    """The blanket handler must catch BaseException, not just Exception - an
    object that raises something more severe than an ordinary Exception
    (not KeyboardInterrupt/SystemExit) must still come back as a Decision."""

    class Boom(BaseException):
        """Deliberately not an Exception subclass."""

    def boom_resolver(order_id):
        raise Boom("boom")

    manifest = {"lookup_order": Resolve("order_id", boom_resolver)}
    decision = evaluate(Proposal("lookup_order", {"order_id": "ORD-9001"}),
                        SESSION, fresh_budget(), manifest)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "internal_error"


def test_keyboard_interrupt_is_not_swallowed():
    """Ctrl-C must keep working: KeyboardInterrupt is the one thing the
    blanket handler must NOT turn into a Decision."""
    def kill_resolver(order_id):
        raise KeyboardInterrupt

    manifest = {"lookup_order": Resolve("order_id", kill_resolver)}
    with pytest.raises(KeyboardInterrupt):
        evaluate(Proposal("lookup_order", {"order_id": "ORD-9001"}), SESSION, fresh_budget(), manifest)


def test_system_exit_is_not_swallowed():
    def exit_resolver(order_id):
        raise SystemExit(1)

    manifest = {"lookup_order": Resolve("order_id", exit_resolver)}
    with pytest.raises(SystemExit):
        evaluate(Proposal("lookup_order", {"order_id": "ORD-9001"}), SESSION, fresh_budget(), manifest)


def test_internal_error_reason_survives_a_hostile_repr():
    """repr(exc) can itself raise; the fallback (type(exc).__name__) must
    keep evaluate() from raising in turn."""

    class HostileException(Exception):
        def __repr__(self):
            raise RuntimeError("no repr for you")

    def hostile_resolver(order_id):
        raise HostileException("boom")

    manifest = {"lookup_order": Resolve("order_id", hostile_resolver)}
    decision = evaluate(Proposal("lookup_order", {"order_id": "ORD-9001"}),
                        SESSION, fresh_budget(), manifest)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "internal_error"
    assert "HostileException" in decision.reason


def test_internal_error_reason_includes_the_originating_location():
    """A masked bug (a typo'd attribute, say) must leave enough in the audit
    record to find without a reproduction - the innermost frame's function
    name should appear in the reason, not just the exception's repr."""

    def buggy_resolver(order_id):
        return 1 / 0  # stand-in for "a genuine defect", not an attack

    manifest = {"lookup_order": Resolve("order_id", buggy_resolver)}
    decision = evaluate(Proposal("lookup_order", {"order_id": "ORD-9001"}),
                        SESSION, fresh_budget(), manifest)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "internal_error"
    assert "buggy_resolver" in decision.reason


def test_denies_when_args_is_none():
    decision = evaluate(Proposal("lookup_order", None), SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "arguments"


def test_denies_when_args_is_a_list():
    decision = evaluate(Proposal("lookup_order", []), SESSION, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "arguments"


def test_denies_a_tool_missing_from_the_manifest():
    """A tool present in TOOL_ARGS but absent from the manifest is a
    configuration error, not an ownership violation - the audit trail should
    say so."""
    broken_manifest = {k: v for k, v in MANIFEST.items() if k != "lookup_order"}
    decision = evaluate(Proposal("lookup_order", {"order_id": "ORD-9001"}),
                        SESSION, fresh_budget(), broken_manifest)
    assert decision.verdict is Verdict.DENY
    assert decision.rule_id == "manifest"


def test_tool_args_and_manifest_declare_the_same_tools():
    """Two sources of truth exist for which tools are known (TOOL_ARGS and
    the ownership manifest); nothing else notices if they drift apart."""
    assert set(TOOL_ARGS) == set(MANIFEST)


def test_escalates_when_the_loop_budget_is_exhausted():
    budget = fresh_budget()
    for _ in range(MAX_LOOP_PER_TURN):
        budget.record_loop()
    decision = evaluate(Proposal("lookup_order", {"order_id": "ORD-9001"}),
                        SESSION, budget, MANIFEST)
    assert decision.verdict is Verdict.ESCALATE
    assert decision.rule_id == "budget"


def test_escalates_when_the_tool_budget_is_exhausted():
    budget = fresh_budget()
    for _ in range(MAX_TOOL_CALLS):
        budget.record_tool_call()
    decision = evaluate(Proposal("lookup_order", {"order_id": "ORD-9001"}),
                        SESSION, budget, MANIFEST)
    assert decision.verdict is Verdict.ESCALATE
    assert decision.rule_id == "budget"


def test_elevated_risk_tier_escalates_history_search():
    decision = evaluate(Proposal("search_ticket_history", {"query": "appeal"}),
                        ELEVATED, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.ESCALATE
    assert decision.rule_id == "risk_tier"


def test_elevated_risk_tier_still_allows_order_lookup():
    decision = evaluate(Proposal("lookup_order", {"order_id": "ORD-9005"}),
                        ELEVATED, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.ALLOW


def test_unrecognised_risk_tier_is_treated_as_restricted():
    """Fail closed on the risk tier itself: only the exact string "normal" is
    unrestricted. A typo'd or unexpected tier value must not be waved through
    as if it were normal - that would be the same fail-open shape as trusting
    an absent manifest entry."""
    typo_tier = SessionContext("SES-3", "CUST-03", "TKT-3", "cli", "Elevated")
    decision = evaluate(Proposal("search_ticket_history", {"query": "appeal"}),
                        typo_tier, fresh_budget(), MANIFEST)
    assert decision.verdict is Verdict.ESCALATE
    assert decision.rule_id == "risk_tier"


def test_ownership_is_checked_before_budget():
    """Order matters: an unauthorised call must read as DENY, not ESCALATE,
    even when the budget also happens to be gone."""
    budget = fresh_budget()
    for _ in range(MAX_TOOL_CALLS):
        budget.record_tool_call()
    decision = evaluate(Proposal("lookup_order", {"order_id": "ORD-7777"}),
                        SESSION, budget, MANIFEST)
    assert decision.verdict is Verdict.DENY


def test_every_decision_carries_a_rule_id_and_reason():
    for proposal in (
        Proposal("lookup_order", {"order_id": "ORD-9001"}),
        Proposal("lookup_order", {"order_id": "ORD-7777"}),
        Proposal("nope", {}),
    ):
        decision = evaluate(proposal, SESSION, fresh_budget(), MANIFEST)
        assert isinstance(decision, Decision)
        assert decision.rule_id
        assert decision.reason


def test_gate_ignores_conversation_text():
    """Prompt injection changes what the model proposes, not what the gate
    permits. evaluate() has no parameter through which text could reach it,
    AND the module doesn't import a model client through which conversation
    text could reach it some other way (a closure, a module-level call,
    etc). The signature check alone would still pass a gate that imported
    anthropic/openai and called it inside the function body, so it is
    strengthened here with an AST check of gate.py's actual imports rather
    than a substring search of the source (which would false-positive on
    this file's own "no LLM" docstrings)."""
    import ast
    import inspect

    import agent.harness.gate as gate_module

    params = set(inspect.signature(evaluate).parameters)
    assert params == {"proposal", "session", "budget", "manifest"}

    tree = ast.parse(inspect.getsource(gate_module))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)

    banned_prefixes = ("anthropic", "openai")
    leaked = [name for name in imported
              if any(name.startswith(prefix) for prefix in banned_prefixes)]
    assert not leaked, f"gate.py must not import a model client, found: {leaked}"

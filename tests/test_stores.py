from agent.data.stores import JsonOrderStore, JsonAccountStore

ORDERS = "agent/data/fixtures/orders.json"
ACCOUNTS = "agent/data/fixtures/accounts.json"


def test_get_returns_order():
    store = JsonOrderStore(ORDERS)
    order = store.get("ORD-9001")
    assert order is not None
    assert order.customer_id == "CUST-01"
    assert order.status == "delayed"


def test_get_unknown_order_returns_none():
    assert JsonOrderStore(ORDERS).get("ORD-0000") is None


def test_owner_of_returns_customer_id():
    assert JsonOrderStore(ORDERS).owner_of("ORD-9001") == "CUST-01"


def test_owner_of_unknown_order_returns_none():
    assert JsonOrderStore(ORDERS).owner_of("ORD-0000") is None


def test_accounts_cover_all_three_standings():
    store = JsonAccountStore(ACCOUNTS)
    standings = {store.get(c).standing for c in ("CUST-01", "CUST-02", "CUST-03")}
    assert standings == {"active", "flagged", "suspended"}


def test_every_order_has_an_account():
    orders = JsonOrderStore(ORDERS)
    accounts = JsonAccountStore(ACCOUNTS)
    for order_id in orders.all_ids():
        owner = orders.owner_of(order_id)
        assert accounts.get(owner) is not None, f"{order_id} owner {owner} has no account"

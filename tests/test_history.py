from agent.memory.history import JsonTicketHistoryStore

TICKETS = "agent/data/fixtures/tickets.json"


def test_header_mentions_customer_and_count():
    header = JsonTicketHistoryStore(TICKETS).header_for("CUST-01")
    assert "CUST-01" in header
    assert "2 prior tickets" in header


def test_header_for_customer_with_no_history():
    header = JsonTicketHistoryStore(TICKETS).header_for("CUST-99")
    assert "no prior tickets" in header


def test_header_is_short():
    header = JsonTicketHistoryStore(TICKETS).header_for("CUST-01")
    assert len(header) < 200, "header is a signpost, not the filing cabinet"


def test_search_is_scoped_to_the_customer():
    store = JsonTicketHistoryStore(TICKETS)
    results = store.search("CUST-01", "delivery")
    assert results
    assert all(t.customer_id == "CUST-01" for t in results)


def test_search_never_leaks_another_customer():
    store = JsonTicketHistoryStore(TICKETS)
    # CUST-02's tickets mention "keyboard"; CUST-01 must not see them.
    assert store.search("CUST-01", "keyboard") == []

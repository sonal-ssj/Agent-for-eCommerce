import pytest

from llm_gateway import (LLMResponse, ToolCall, ToolCallingUnsupported,
                         call_llm_sync, _to_response)

TOOLS = [{
    "name": "lookup_order",
    "description": "Look up an order.",
    "input_schema": {"type": "object",
                     "properties": {"order_id": {"type": "string"}},
                     "required": ["order_id"]},
}]


def raw(content=None, tool_calls=None):
    """An OpenAI-shaped response, which is what LiteLLM normalises everything to."""
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {"model": "groq/llama-3.3-70b-versatile",
            "choices": [{"message": message, "finish_reason": "stop"}]}


def test_plain_text_response_is_an_answer():
    response = _to_response(raw(content="Your order is delayed."), tools=None)
    assert response.text == "Your order is delayed."
    assert response.tool_calls == []
    assert response.is_answer


def test_tool_call_is_parsed_with_arguments_decoded():
    response = _to_response(raw(content=None, tool_calls=[{
        "id": "call_1", "type": "function",
        "function": {"name": "lookup_order",
                     "arguments": '{"order_id": "ORD-9001"}'},
    }]), tools=TOOLS)
    assert response.tool_calls == [ToolCall("lookup_order", {"order_id": "ORD-9001"})]
    assert not response.is_answer


def test_several_tool_calls_are_all_parsed():
    response = _to_response(raw(tool_calls=[
        {"function": {"name": "lookup_order", "arguments": '{"order_id": "ORD-9001"}'}},
        {"function": {"name": "check_account_status", "arguments": '{"customer_id": "CUST-01"}'}},
    ]), tools=TOOLS)
    assert [call.name for call in response.tool_calls] == [
        "lookup_order", "check_account_status"]


def test_malformed_tool_arguments_do_not_crash():
    """A model emitting broken JSON must not take the agent down."""
    response = _to_response(raw(tool_calls=[
        {"function": {"name": "lookup_order", "arguments": "{not json"}},
    ]), tools=TOOLS)
    assert response.tool_calls[0].arguments == {}


def test_model_ignoring_the_tool_schema_raises_a_distinct_error():
    """Tool-calling support is uneven across providers. A model that answers in
    prose when tools were offered and no answer was possible must be
    distinguishable from a model that legitimately chose to answer."""
    with pytest.raises(ToolCallingUnsupported, match="did not return a tool call"):
        _to_response(raw(content="I would look up ORD-9001 for you."),
                     tools=TOOLS, require_tool_call=True)


def test_require_tool_call_is_off_by_default():
    response = _to_response(raw(content="Just answering."), tools=TOOLS)
    assert response.is_answer


def test_empty_content_becomes_empty_string_not_none():
    assert _to_response(raw(content=None), tools=None).text == ""


def test_raw_response_is_preserved_for_debugging():
    payload = raw(content="hi")
    assert _to_response(payload, tools=None).raw is payload


def test_gateway_does_not_import_the_agent_package():
    """llm_gateway.py must be copyable into another project unchanged."""
    source = open("llm_gateway.py").read()
    assert "from agent" not in source
    assert "import agent" not in source


def test_sync_wrapper_exists_and_is_callable():
    assert callable(call_llm_sync)

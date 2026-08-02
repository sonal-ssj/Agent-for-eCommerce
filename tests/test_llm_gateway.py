from pathlib import Path

import pytest

import llm_gateway as gw
from llm_gateway import (LLMResponse, MalformedProviderResponse, ToolCall,
                         ToolCallingUnsupported, _openai_tools, _to_response,
                         call_llm, call_llm_sync)

# Anchored to the repo root regardless of the CWD pytest is invoked from.
GATEWAY_SOURCE_PATH = Path(__file__).resolve().parent.parent / "llm_gateway.py"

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


class _FakeAcompletion:
    """Stand-in for litellm.acompletion. Records the kwargs it was called
    with so tests can assert on what call_llm/call_llm_sync actually send,
    with no network access and no API key."""

    def __init__(self, response=None):
        self._response = response if response is not None else raw(content="ok")
        self.calls = []

    async def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self._response


# --- basic response parsing -------------------------------------------------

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


def test_several_tool_calls_are_all_parsed_with_their_own_arguments():
    """Asserting names alone would pass even if arguments were dropped on
    every call after the first — assert full equality instead."""
    response = _to_response(raw(tool_calls=[
        {"function": {"name": "lookup_order", "arguments": '{"order_id": "ORD-9001"}'}},
        {"function": {"name": "check_account_status", "arguments": '{"customer_id": "CUST-01"}'}},
    ]), tools=TOOLS)
    assert response.tool_calls == [
        ToolCall("lookup_order", {"order_id": "ORD-9001"}),
        ToolCall("check_account_status", {"customer_id": "CUST-01"}),
    ]


def test_malformed_tool_arguments_do_not_crash():
    """A model emitting broken JSON must not take the agent down."""
    response = _to_response(raw(tool_calls=[
        {"function": {"name": "lookup_order", "arguments": "{not json"}},
    ]), tools=TOOLS)
    assert response.tool_calls[0].arguments == {}


def test_dict_valued_arguments_are_used_as_is():
    """Some providers (Ollama, some Gemini paths via LiteLLM) hand back
    already-decoded dict arguments rather than a JSON string. That is a
    normal response shape, not a malformed one, and must not be discarded."""
    response = _to_response(raw(tool_calls=[
        {"function": {"name": "lookup_order",
                     "arguments": {"order_id": "ORD-9001"}}},
    ]), tools=TOOLS)
    assert response.tool_calls == [ToolCall("lookup_order", {"order_id": "ORD-9001"})]


def test_dict_and_json_string_arguments_round_trip_to_the_same_result():
    from_string = _to_response(raw(tool_calls=[
        {"function": {"name": "lookup_order",
                     "arguments": '{"order_id": "ORD-9001"}'}},
    ]), tools=TOOLS)
    from_dict = _to_response(raw(tool_calls=[
        {"function": {"name": "lookup_order",
                     "arguments": {"order_id": "ORD-9001"}}},
    ]), tools=TOOLS)
    assert from_string.tool_calls == from_dict.tool_calls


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


# --- malformed provider payloads raise a named, gateway-specific error -----

def test_tool_call_without_function_field_raises_malformed_response():
    with pytest.raises(MalformedProviderResponse, match="no 'function' field"):
        _to_response(raw(tool_calls=[{"id": "call_1", "type": "function"}]),
                     tools=TOOLS)


def test_tool_call_without_name_raises_malformed_response():
    with pytest.raises(MalformedProviderResponse, match="no function name"):
        _to_response(raw(tool_calls=[{"function": {"arguments": "{}"}}]),
                     tools=TOOLS)


def test_response_with_empty_choices_raises_malformed_response_naming_the_model():
    payload = {"model": "groq/llama-3.3-70b-versatile", "choices": []}
    with pytest.raises(MalformedProviderResponse, match="groq/llama-3.3-70b-versatile"):
        _to_response(payload, tools=None)


def test_response_missing_choices_key_entirely_raises_malformed_response():
    payload = {"model": "some/model"}
    with pytest.raises(MalformedProviderResponse, match="some/model"):
        _to_response(payload, tools=None)


# --- _openai_tools: the conversion silently breaks every tool call if wrong -

def test_anthropic_shaped_tool_converts_to_openai_shape():
    converted = _openai_tools(TOOLS)
    assert converted == [{
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up an order.",
            "parameters": TOOLS[0]["input_schema"],
        },
    }]


def test_openai_shaped_tool_passes_through_untouched():
    already_openai = [{
        "type": "function",
        "function": {"name": "lookup_order", "description": "x", "parameters": {}},
    }]
    assert _openai_tools(already_openai) == already_openai


def test_parameters_key_is_used_when_input_schema_is_absent():
    tool = [{"name": "lookup_order", "description": "x",
             "parameters": {"type": "object", "properties": {"a": {}}}}]
    converted = _openai_tools(tool)
    assert converted[0]["function"]["parameters"] == {
        "type": "object", "properties": {"a": {}}}


def test_missing_schema_defaults_to_an_empty_object_schema_not_a_bare_dict():
    """OpenAI-compatible endpoints expect an object schema; a bare {} is
    rejected by some of them."""
    tool = [{"name": "no_schema_tool", "description": "x"}]
    converted = _openai_tools(tool)
    assert converted[0]["function"]["parameters"] == {
        "type": "object", "properties": {}}


def test_empty_tools_list_yields_none():
    assert _openai_tools([]) is None


def test_none_tools_yields_none():
    assert _openai_tools(None) is None


def test_tool_missing_name_raises_key_error():
    """A tool declared without a name is a caller bug in this project's own
    tool schema, not a provider-side quirk — it should fail immediately and
    loudly rather than be sent to the provider as a nameless function."""
    with pytest.raises(KeyError):
        _openai_tools([{"description": "no name here"}])


# --- call_llm / call_llm_sync: mockable offline, no network, no API key ---

def test_call_llm_sync_converts_tools_to_openai_shape(monkeypatch):
    fake = _FakeAcompletion()
    monkeypatch.setattr(gw.litellm, "acompletion", fake)
    call_llm_sync([{"role": "user", "content": "hi"}],
                  model="anthropic/claude-sonnet-5", tools=TOOLS)
    sent_tools = fake.calls[0]["tools"]
    assert sent_tools[0]["type"] == "function"
    assert sent_tools[0]["function"]["name"] == "lookup_order"
    assert sent_tools[0]["function"]["parameters"] == TOOLS[0]["input_schema"]


def test_call_llm_sync_sets_base_url_and_api_key_when_litellm_base_url_is_set(monkeypatch):
    fake = _FakeAcompletion()
    monkeypatch.setattr(gw.litellm, "acompletion", fake)
    monkeypatch.setenv("LITELLM_BASE_URL", "http://localhost:4000")
    monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-test-master")
    call_llm_sync([{"role": "user", "content": "hi"}],
                  model="groq/llama-3.3-70b-versatile")
    assert fake.calls[0]["base_url"] == "http://localhost:4000"
    assert fake.calls[0]["api_key"] == "sk-test-master"


def test_call_llm_sync_omits_base_url_when_litellm_base_url_is_not_set(monkeypatch):
    fake = _FakeAcompletion()
    monkeypatch.setattr(gw.litellm, "acompletion", fake)
    monkeypatch.delenv("LITELLM_BASE_URL", raising=False)
    call_llm_sync([{"role": "user", "content": "hi"}], model="anthropic/claude-sonnet-5")
    assert "base_url" not in fake.calls[0]
    assert "api_key" not in fake.calls[0]


def test_call_llm_sync_sets_api_base_for_ollama_models(monkeypatch):
    fake = _FakeAcompletion()
    monkeypatch.setattr(gw.litellm, "acompletion", fake)
    monkeypatch.delenv("LITELLM_BASE_URL", raising=False)
    call_llm_sync([{"role": "user", "content": "hi"}], model="ollama/llama3.1")
    assert fake.calls[0]["api_base"] == gw.OLLAMA_BASE


def test_call_llm_sync_does_not_set_api_base_for_non_ollama_models(monkeypatch):
    fake = _FakeAcompletion()
    monkeypatch.setattr(gw.litellm, "acompletion", fake)
    monkeypatch.delenv("LITELLM_BASE_URL", raising=False)
    call_llm_sync([{"role": "user", "content": "hi"}], model="anthropic/claude-sonnet-5")
    assert "api_base" not in fake.calls[0]


@pytest.mark.asyncio
async def test_call_llm_returns_a_parsed_llm_response(monkeypatch):
    fake = _FakeAcompletion(response=raw(content="direct call works"))
    monkeypatch.setattr(gw.litellm, "acompletion", fake)
    response = await call_llm([{"role": "user", "content": "hi"}],
                              model="anthropic/claude-sonnet-5")
    assert response.text == "direct call works"
    assert response.is_answer


def test_call_llm_sync_delegates_to_call_llm(monkeypatch):
    """call_llm_sync must not duplicate call_llm's logic — it should call it."""
    recorded = {}

    async def fake_call_llm(messages, model, tools=None, temperature=0.0,
                            max_tokens=1024, require_tool_call=False):
        recorded["args"] = (messages, model, tools, temperature, max_tokens,
                            require_tool_call)
        return LLMResponse(text="delegated", model=model)

    monkeypatch.setattr(gw, "call_llm", fake_call_llm)
    result = call_llm_sync([{"role": "user", "content": "hi"}],
                          model="anthropic/claude-sonnet-5", tools=TOOLS,
                          require_tool_call=True)
    assert result.text == "delegated"
    messages, model, tools, temperature, max_tokens, require_tool_call = recorded["args"]
    assert model == "anthropic/claude-sonnet-5"
    assert tools == TOOLS
    assert require_tool_call is True


# --- portability / interface guards ----------------------------------------

def test_gateway_does_not_import_the_agent_package():
    """llm_gateway.py must be copyable into another project unchanged."""
    source = GATEWAY_SOURCE_PATH.read_text()
    assert "from agent" not in source
    assert "import agent" not in source


def test_sync_wrapper_exists_and_is_callable():
    assert callable(call_llm_sync)

"""Unified LLM gateway.

One function, every provider. The provider is chosen by the model string —
there are no provider classes to swap between:

    call_llm(messages, model="anthropic/claude-sonnet-5")
    call_llm(messages, model="groq/llama-3.3-70b-versatile")
    call_llm(messages, model="openrouter/anthropic/claude-sonnet-4")
    call_llm(messages, model="ollama/llama3.1")

By default LiteLLM routes in-process and calls the provider's API directly, so
nothing extra needs to be running. Set LITELLM_BASE_URL to send the identical
call through a LiteLLM proxy instead (see litellm_config.yaml) — the caller
cannot tell the difference.

This module imports nothing from the project it lives in. Copy it as-is.
"""
import asyncio
import json
import os
from dataclasses import dataclass, field
from typing import Any

import litellm

OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


class ToolCallingUnsupported(RuntimeError):
    """The caller required a tool call and the model did not return one.

    Raised rather than returned so this is distinguishable from a normal text
    answer: it reports only that a tool call was demanded and not produced —
    the model may have chosen to answer, or it may be unable to emit tool
    calls at all. Either way, silently downgrading this to a plain answer
    would hide the mismatch from the caller.
    """


class MalformedProviderResponse(RuntimeError):
    """The provider returned a payload this gateway could not parse.

    Raised with the model name and the offending shape so the caller can tell
    which provider misbehaved, instead of a bare KeyError/IndexError bubbling
    up from deep inside the parsing logic.
    """


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict


@dataclass(frozen=True)
class LLMResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    raw: Any = None

    @property
    def is_answer(self) -> bool:
        return not self.tool_calls


def _openai_tools(tools: list[dict] | None) -> list[dict] | None:
    """Accept Anthropic-style tool dicts and emit OpenAI-style ones.

    Tools are declared once, in Anthropic's shape (`input_schema`). LiteLLM
    speaks OpenAI's shape (`function.parameters`). Converting here keeps that
    detail out of every caller.
    """
    if not tools:
        return None
    converted = []
    for tool in tools:
        if "function" in tool:
            converted.append(tool)
            continue
        if "input_schema" in tool:
            schema = tool["input_schema"]
        elif "parameters" in tool:
            schema = tool["parameters"]
        else:
            # OpenAI-compatible endpoints expect an object schema, not a bare
            # {} — some reject the latter outright.
            schema = {"type": "object", "properties": {}}
        converted.append({
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": schema,
            },
        })
    return converted


def _to_response(raw: Any, tools: list[dict] | None,
                 require_tool_call: bool = False) -> LLMResponse:
    """Normalise an OpenAI-shaped payload into LLMResponse.

    Split out from call_llm so the parsing is testable without a network call.
    """
    payload = raw if isinstance(raw, dict) else raw.model_dump()
    try:
        message = payload["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise MalformedProviderResponse(
            f"model {payload.get('model', '<unknown>')!r} returned a payload "
            f"without the expected choices[0].message shape: {payload!r}"
        ) from exc

    calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function")
        if function is None:
            raise MalformedProviderResponse(
                f"model {payload.get('model', '<unknown>')!r} returned a tool "
                f"call with no 'function' field: {call!r}"
            )
        name = function.get("name")
        if not name:
            raise MalformedProviderResponse(
                f"model {payload.get('model', '<unknown>')!r} returned a tool "
                f"call with no function name: {function!r}"
            )
        raw_arguments = function.get("arguments")
        if isinstance(raw_arguments, dict):
            # Some providers (Ollama, some Gemini paths via LiteLLM) return
            # arguments already decoded — that is a normal response shape,
            # not a malformed one, and must not be discarded.
            arguments = raw_arguments
        else:
            try:
                arguments = json.loads(raw_arguments or "{}")
            except (json.JSONDecodeError, TypeError):
                # A model emitting broken JSON must not take the agent down.
                # Downgrading to {} is a deliberate choice for THIS case only
                # (invalid JSON) — a caller further downstream can then reject
                # the call for missing required arguments.
                arguments = {}
        calls.append(ToolCall(name=name, arguments=arguments))

    if require_tool_call and tools and not calls:
        raise ToolCallingUnsupported(
            f"model {payload.get('model')!r} did not return a tool call "
            f"despite {len(tools)} tool(s) being offered — it may not support "
            f"tool calling"
        )

    return LLMResponse(
        text=message.get("content") or "",
        tool_calls=calls,
        model=payload.get("model", ""),
        raw=raw,
    )


async def call_llm(messages: list[dict], model: str, tools: list[dict] | None = None,
                   temperature: float = 0.0, max_tokens: int = 1024,
                   require_tool_call: bool = False) -> LLMResponse:
    """Call any provider. Switch providers by changing `model` alone."""
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        kwargs["tools"] = _openai_tools(tools)

    base_url = os.getenv("LITELLM_BASE_URL")
    if base_url:
        kwargs["base_url"] = base_url
        kwargs["api_key"] = os.getenv("LITELLM_MASTER_KEY", "sk-not-needed")
    elif model.startswith("ollama/"):
        kwargs["api_base"] = OLLAMA_BASE

    raw = await litellm.acompletion(**kwargs)
    return _to_response(raw, tools, require_tool_call)


def call_llm_sync(messages: list[dict], model: str, tools: list[dict] | None = None,
                  temperature: float = 0.0, max_tokens: int = 1024,
                  require_tool_call: bool = False) -> LLMResponse:
    """Blocking wrapper around call_llm, for synchronous callers."""
    return asyncio.run(call_llm(messages, model, tools, temperature,
                                max_tokens, require_tool_call))

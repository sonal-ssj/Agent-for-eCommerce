"""A deterministic test double for `Deps.llm`.

Not a mock and not a real model: it hands back canned `LLMResponse` objects,
in call order, so a test can say exactly what "the model" said at each step
of a node under test. Calling it past the end of the configured queue
returns a fixed benign default rather than raising — several nodes (e.g.
`retrieve`'s relevance check) call the LLM at least once on every
non-abstained path, and not every test that exercises one of those nodes
cares to script that particular call. Tests that DO care (e.g. that the
relevance check can actually flip an outcome) queue a response for it
explicitly.

Every call is recorded in `.calls` so a test can assert the LLM was invoked
the expected number of times — the failure mode this project keeps running
into is a node that "looks wired up" but never actually calls out to the
model on the path that was supposed to exercise it.
"""
from llm_gateway import LLMResponse

# Deliberately does not contain "IRRELEVANT" and is not valid confidence
# JSON: an un-scripted call must never look like a real classify or
# relevance-check answer, it should just be an inert stand-in.
DEFAULT_RESPONSE = LLMResponse(text="RELEVANT", tool_calls=[])


class FakeLLM:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def __call__(self, messages, tools=None) -> LLMResponse:
        self.calls.append({"messages": messages, "tools": tools})
        if self._responses:
            return self._responses.pop(0)
        return DEFAULT_RESPONSE

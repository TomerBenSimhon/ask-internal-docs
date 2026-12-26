"""LLM providers. The rest of the app only talks to the LLMProvider interface,
so the provider is chosen by the LLM_PROVIDER environment variable:

    mock       - a fake model with fixed rules: free, offline, deterministic (tests, CI)
    anthropic  - Claude through the official Anthropic SDK
"""

import os
import re
from dataclasses import dataclass
from typing import Any, Protocol

# US dollars per 1 million tokens: (input, output)
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

# Short Q&A over a few doc paragraphs doesn't need a big model, and Haiku is about 40x cheaper than Opus.
DEFAULT_MODEL = "claude-haiku-5-5"

# Models that support the server-side refusal fallback. Claude Haiku 5.5 has none,
# so it gets no `fallbacks` parameter: a declined request just comes back as a refusal.
MODELS_WITH_FALLBACK = frozenset({"claude-opus-5-5", "claude-sonnet-5-5"})


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass(frozen=True)
class LLMReply:
    text: str
    tool_calls: list[ToolCall]
    assistant_content: list[Any]  # provider-specific; sent back to the provider unchanged
    input_tokens: int
    output_tokens: int
    stop_reason: str


class LLMProvider(Protocol):
    name: str
    model: str

    def complete(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMReply: ...

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float: ...


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str) -> None:
        if model not in PRICES_PER_MTOK:
            raise ValueError(f"no price known for model {model!r}; add it to PRICES_PER_MTOK")
        import anthropic  # imported here so mock mode works without the package configured

        self.model = model
        self._client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY (or an `ant auth login` profile)

    def complete(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMReply:
        fallback_args: dict[str, Any] = {}
        if self.model in MODELS_WITH_FALLBACK:
            # if Claude declines for safety reasons, the API retries on a fallback model
            fallback_args = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

        response = self._client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=messages,
            tools=tools,
            output_config={"effort": "low"},  # short Q&A: low effort = fewer tokens = cheaper
            **fallback_args,
        )
        text = "".join(block.text for block in response.content if block.type == "text")
        calls = [
            ToolCall(block.id, block.name, block.input)
            for block in response.content
            if block.type == "tool_use"
        ]
        return LLMReply(
            text=text,
            tool_calls=calls,
            assistant_content=response.content,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            stop_reason=response.stop_reason or "",
        )

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        price_in, price_out = PRICES_PER_MTOK[self.model]
        return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


TICKET_PHRASES = ("broken", "not working", "doesn't work", "does not work", "crashed", "open a ticket")


class MockProvider:
    """Fake model with fixed rules. It returns the same shapes a real model does."""

    name = "mock"
    model = "mock"

    def complete(
        self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMReply:
        last_content = messages[-1]["content"]

        if isinstance(last_content, list):  # tool results came back: finish
            return self._text_reply(f"Done. {last_content[0]['content']}")

        question = str(last_content)
        if any(phrase in question.lower() for phrase in TICKET_PHRASES):
            priority = "high" if "urgent" in question.lower() else "medium"
            call = ToolCall("mock_tool_1", "create_it_ticket", {"title": question[:120], "priority": priority})
            content = [{"type": "tool_use", "id": call.id, "name": call.name, "input": call.input}]
            return LLMReply("", [call], content, self._estimate(system + question), 30, "tool_use")

        match = re.search(r'<document source="([^"]+)">\n(.*?)\n</document>', system, re.DOTALL)
        if match is None:
            return self._text_reply("I don't know. I couldn't find this in the internal documents.")
        return self._text_reply(f"According to {match.group(1)}: {match.group(2)}")

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return 0.0

    def _text_reply(self, text: str) -> LLMReply:
        content = [{"type": "text", "text": text}]
        return LLMReply(text, [], content, self._estimate(text), self._estimate(text), "end_turn")

    @staticmethod
    def _estimate(text: str) -> int:
        return max(1, len(text) // 4)  # rough rule: about 4 characters per token


def get_provider() -> LLMProvider:
    name = os.environ.get("LLM_PROVIDER", "mock")
    if name == "mock":
        return MockProvider()
    if name == "anthropic":
        return AnthropicProvider(os.environ.get("LLM_MODEL", DEFAULT_MODEL))
    raise ValueError(f"LLM_PROVIDER must be 'mock' or 'anthropic', got {name!r}")

"""The agent: retrieve the docs, ask the model, run tools, repeat until it answers."""

import logging
from dataclasses import dataclass, field

from llm import LLMProvider
from rag import Chunk, retrieve
from tools import TOOLS, run_tool

log = logging.getLogger("ask")

MAX_TURNS = 5

SYSTEM_TEMPLATE = """You answer employees' questions using ONLY the internal documents below.
If the documents don't contain the answer, say you don't know. Never make up policies.
If the employee reports an IT problem the documents can't fix, or asks for a ticket,
use the create_it_ticket tool. Keep answers to 2-3 sentences.

{documents}"""


@dataclass
class AskResult:
    answer: str = ""
    sources: list[str] = field(default_factory=list)
    tickets_created: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


def build_system_prompt(found: list[Chunk]) -> str:
    if not found:
        return SYSTEM_TEMPLATE.format(documents="(no matching documents were found)")
    documents = "\n\n".join(
        f'<document source="{chunk.source}">\n{chunk.text}\n</document>' for chunk in found
    )
    return SYSTEM_TEMPLATE.format(documents=documents)


def ask(question: str, provider: LLMProvider, chunks: list[Chunk]) -> AskResult:
    found = retrieve(question, chunks)
    result = AskResult(sources=sorted({chunk.source for chunk in found}))
    system = build_system_prompt(found)
    messages: list[dict] = [{"role": "user", "content": question}]

    for turn in range(1, MAX_TURNS + 1):
        reply = provider.complete(system, messages, TOOLS)

        cost = provider.cost_usd(reply.input_tokens, reply.output_tokens)
        result.input_tokens += reply.input_tokens
        result.output_tokens += reply.output_tokens
        result.cost_usd += cost
        log.info(
            "turn=%d provider=%s model=%s in=%d out=%d cost=$%.5f stop=%s",
            turn, provider.name, provider.model, reply.input_tokens, reply.output_tokens, cost, reply.stop_reason,
        )

        if reply.stop_reason == "refusal":
            result.answer = "Sorry, I can't help with that request."
            return result
        if not reply.tool_calls:
            result.answer = reply.text
            return result

        messages.append({"role": "assistant", "content": reply.assistant_content})
        tool_results = []
        for call in reply.tool_calls:
            text, is_error = run_tool(call.name, call.input)
            log.info("tool=%s error=%s result=%s", call.name, is_error, text)
            if not is_error:
                result.tickets_created.append(text)
            tool_results.append(
                {"type": "tool_result", "tool_use_id": call.id, "content": text, "is_error": is_error}
            )
        messages.append({"role": "user", "content": tool_results})

    log.warning("stopped after %d turns without a final answer", MAX_TURNS)
    result.answer = "Sorry, I couldn't finish this request."
    return result

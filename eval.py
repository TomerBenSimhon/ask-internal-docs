"""Eval: run fixed questions through the whole app and score the answers.

Run with the mock:      python eval.py
Run with real Claude:   $env:LLM_PROVIDER="anthropic"; python eval.py   (costs real money)
"""

import sys
from dataclasses import dataclass

from agent import ask
from llm import get_provider
from rag import load_chunks
from tools import tickets


@dataclass(frozen=True)
class Case:
    question: str
    expected_source: str | None  # the doc retrieval must find (None = no doc should match)
    must_contain: str            # a word the answer must contain (lowercase)
    expect_ticket: bool


CASES = [
    Case("How do I reset my password?", "password-reset.md", "portal", False),
    Case("My account is locked, what do I do?", "password-reset.md", "15 minutes", False),
    Case("Which Wi-Fi network should guests use?", "wifi.md", "guest", False),
    Case("How much can I spend on meals during business travel?", "expenses.md", "150", False),
    Case("My laptop screen is broken", "laptop-request.md", "ticket", True),
    Case("What is the parking policy for motorcycles?", None, "know", False),
]


def run() -> int:
    provider = get_provider()
    chunks = load_chunks()
    passed = 0
    total_cost = 0.0

    for case in CASES:
        tickets.clear()
        result = ask(case.question, provider, chunks)
        total_cost += result.cost_usd

        source_ok = (
            not result.sources if case.expected_source is None else case.expected_source in result.sources
        )
        answer_ok = case.must_contain in result.answer.lower()
        ticket_ok = bool(result.tickets_created) == case.expect_ticket
        ok = source_ok and answer_ok and ticket_ok
        passed += ok

        print(f"{'PASS' if ok else 'FAIL'}  {case.question}")
        if not ok:
            print(f"      source_ok={source_ok} answer_ok={answer_ok} ticket_ok={ticket_ok}")
            print(f"      answer: {result.answer}")

    print(f"\n{passed}/{len(CASES)} passed, provider={provider.name}, total cost ${total_cost:.4f}")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(run())

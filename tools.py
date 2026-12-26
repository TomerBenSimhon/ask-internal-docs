"""The one tool the model may call: create_it_ticket."""

from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError


class TicketRequest(BaseModel):
    title: str = Field(min_length=3, max_length=120)
    priority: Literal["low", "medium", "high"]


class Ticket(TicketRequest):
    id: int


tickets: list[Ticket] = []

CREATE_IT_TICKET: dict[str, Any] = {
    "name": "create_it_ticket",
    "description": (
        "Open an IT support ticket. Use it only when the employee reports an IT problem "
        "that the documents cannot solve, or when they ask for a ticket."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "A short summary of the problem."},
            "priority": {"type": "string", "enum": ["low", "medium", "high"]},
        },
        "required": ["title", "priority"],
        "additionalProperties": False,
    },
}

TOOLS: list[dict[str, Any]] = [CREATE_IT_TICKET]


def run_tool(name: str, tool_input: dict[str, Any]) -> tuple[str, bool]:
    """Run a tool the model asked for. Returns (result text, is_error)."""
    if name != "create_it_ticket":
        return f"Unknown tool: {name}", True
    try:
        request = TicketRequest.model_validate(tool_input)
    except ValidationError as e:
        return f"Invalid ticket input: {e}", True

    ticket = Ticket(id=len(tickets) + 1, **request.model_dump())
    tickets.append(ticket)
    return f"Created ticket #{ticket.id} ({ticket.priority}): {ticket.title}", False

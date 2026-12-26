import logging
from functools import lru_cache
from typing import Annotated

from agent import ask
from fastapi import Depends, FastAPI
from llm import LLMProvider, get_provider
from pydantic import BaseModel, Field
from rag import load_chunks

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
)

app = FastAPI(title="ask-internal-docs")
CHUNKS = load_chunks()


@lru_cache
def get_llm() -> LLMProvider:
    return get_provider()


Llm = Annotated[LLMProvider, Depends(get_llm)]


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
    tickets_created: list[str]
    input_tokens: int
    output_tokens: int
    cost_usd: float


@app.get("/health")
def health(llm: Llm) -> dict[str, str]:
    return {"status": "ok", "provider": llm.name, "model": llm.model}


@app.post("/ask")
def ask_endpoint(request: AskRequest, llm: Llm) -> AskResponse:
    result = ask(request.question, llm, CHUNKS)
    return AskResponse(
        answer=result.answer,
        sources=result.sources,
        tickets_created=result.tickets_created,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        cost_usd=round(result.cost_usd, 6),
    )

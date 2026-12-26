# ask-internal-docs

A small AI assistant for employees: it answers questions from internal IT and HR docs (RAG),
and it can open an IT ticket through a tool when the docs can't solve the problem.

This is a practice project I built with Claude to learn how RAG, tool use and evals work. The docs are made up.

## How it works

```
POST /ask {"question": "..."}
   │
   ├─ 1. retrieve   rag.py     find the 2 doc paragraphs that best match the question
   ├─ 2. prompt     agent.py   put them in the system prompt: "answer ONLY from these"
   ├─ 3. call LLM   llm.py     mock or Claude, chosen by LLM_PROVIDER
   ├─ 4. tool loop  agent.py   if the model asks for create_it_ticket: run it, send the result back, repeat
   └─ 5. log        agent.py   tokens and cost of every call
```

## Run it

```powershell
pip install -r requirements.txt
fastapi dev main.py              # mock LLM: free, no key
pytest -v                        # 7 tests
python eval.py                   # 6 eval questions
```

With real Claude (costs money; the key is never stored in the repo):

```powershell
$env:ANTHROPIC_API_KEY = "<your key>"
$env:LLM_PROVIDER = "anthropic"
fastapi dev main.py
```

`LLM_MODEL` picks the model (default `claude-haiku-5-5`, the cheapest; `claude-sonnet-5-5` and `claude-opus-5-5` also work).

## Docker

```powershell
docker build -t ask-internal-docs .
docker run -p 8000:8000 ask-internal-docs
```

## What a production version would change

- Retrieval: embeddings + a vector database instead of keyword matching.
- Tickets: a real ticket system (an API call) instead of an in-memory list.
- Auth: Entra ID sign-in, so only employees can ask, and per-user logs.
- Cost: prompt caching for the fixed part of the prompt, and a cheaper model where the eval shows quality holds.

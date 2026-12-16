# CloudDash Support

Multi-agent customer support for a (fictional) cloud monitoring SaaS called CloudDash.
A triage agent routes each message to a technical, billing or escalation agent; answers
are grounded in a 20-article knowledge base through hybrid retrieval, and every reply
passes input and output guardrails.

The interesting part is what happens when one message needs more than one agent, e.g.
*"check whether my SSO issue is fixed, then upgrade me to Enterprise"*. Technical support
answers the first half, hands over to billing with the extracted entities, billing answers
the second half, and the customer gets one combined reply in the same turn.

## How a message flows

```
message
  -> input guardrail        (prompt injection, off-topic)
  -> current agent          (triage / technical / billing / escalation)
  -> handover?              (entities merged, logged, next agent runs on same message)
  -> merge all replies
  -> output guardrail       (PII redaction, numbers must appear in retrieved KB text)
  -> reply
```

The orchestrator is a plain `for` loop with a hop cap (`orchestration/orchestrator.py`),
not a graph framework. I started with LangGraph and removed it: the flow is small enough
that a loop is easier to read, test and debug.

## Retrieval

- **Dense:** ChromaDB with `all-MiniLM-L6-v2` embeddings.
- **Sparse:** BM25, which wins on exact terms like product names and error codes.
- **Fusion:** Reciprocal Rank Fusion. Cosine and BM25 scores are on different scales,
  so RRF combines rank positions instead of raw scores.
- **Rerank:** one batched LLM call scores the shortlist 0-5; RRF score breaks ties;
  a small boost if the article applies to the customer's plan.
- **Chunking:** one chunk per article. Articles are 60-150 words and splitting a
  5-step fix in half hurts more than it helps.

If nothing relevant is retrieved, the technical agent says so and escalates instead of guessing.

## Running it

Works with no API key: a deterministic mock LLM and hashed mock embeddings are used,
so tests and the demo run offline.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest -q                               # 30 tests: routing, retrieval, guardrails, handover
python -m run_demo                      # 4 end-to-end scenarios
uvicorn api.main:app --port 8000        # REST API, docs at /docs
streamlit run ui/app.py                 # chat UI with handover trace in the sidebar
python -m cli.main                      # terminal chat
```

To use a real model, copy `.env.example` to `.env` and set `GROQ_API_KEY`
(default model `llama-3.3-70b-versatile`).

Docker: `docker build -t clouddash . && docker run -p 8000:8000 -p 8501:8501 clouddash`

## Layout

```
agents/          triage, technical, billing, escalation (one class each)
config/          agents.yaml: prompts, KB scope, routing + handover keywords
orchestration/   message loop and agent registry
retrieval/       chroma, bm25, rrf, reranker, query rewriting, chunking
guardrails/      input + output checks
handover/        handover protocol + audit log
knowledge_base/  20 KB articles + ingestion
api/ ui/ cli/    FastAPI, Streamlit, terminal
tests/
```

Adding an agent: write a class extending `BaseAgent`, add a block to `config/agents.yaml`,
add the name to `AgentName` in `models/schemas.py`. The orchestrator doesn't change.

## Limitations

- Conversation state is in memory; logs are JSONL files. Fine for one process, not for replicas.
- The mock LLM is keyword-based and the mock embeddings aren't semantic. They exist for tests.
- PII redaction is regex only.
- No auth or rate limiting on the API.

More detail on the design choices in [ARCHITECTURE.md](ARCHITECTURE.md).

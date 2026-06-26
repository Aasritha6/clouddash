# CloudDash Multi-Agent Customer Support System

A prototype multi-agent customer support system for **CloudDash**, a
fictional cloud infrastructure monitoring SaaS. Built for the AI Engineering
Intern take-home assessment.

Four agents (Triage, Technical Support, Billing, Escalation) collaborate
over a shared conversation state, orchestrated as a **custom while-loop
state machine**, grounded in a 20-article knowledge base via hybrid
(**ChromaDB semantic embeddings + BM25 keyword**) retrieval with an LLM
reranking pass, with a config-driven handover protocol, structured/audited
logging, and input/output guardrails. See **[ARCHITECTURE.md](ARCHITECTURE.md)**
for the full design write-up, trade-offs, and "how to add a new agent"
walkthrough.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The system runs **out of the box with zero configuration**, using
deterministic mock LLM and embedding clients (see "LLM & embedding provider"
below). To use real Gemini-powered agents and embeddings:

```bash
cp .env.example .env
# edit .env and set GEMINI_API_KEY=...
```

### Run the 4 assessment test scenarios end-to-end

```bash
python3 -m run_demo
```

### CLI chat interface

```bash
python3 -m cli.main
```

### Web UI

```bash
streamlit run ui/app.py
```

### REST API

```bash
uvicorn api.main:app --reload --port 8000
```

```bash
# start a conversation
curl -X POST http://localhost:8000/conversations
# => {"conversation_id": "conv_..."}

# send a message
curl -X POST http://localhost:8000/conversations/<conversation_id>/messages \
  -H 'Content-Type: application/json' \
  -d '{"message": "My alerts stopped firing after I rotated my AWS credentials."}'

# inspect full conversation state
curl http://localhost:8000/conversations/<conversation_id>

# inspect the structured trace log for this conversation
curl http://localhost:8000/conversations/<conversation_id>/trace

# inspect the handover audit trail for this conversation
curl http://localhost:8000/conversations/<conversation_id>/handovers
```

Interactive API docs (Swagger UI) are auto-served at `/docs` once the server
is running.

### Tests

```bash
pytest tests/ -v
```

30 tests covering retrieval relevance, intent routing, the handover
protocol (entity preservation, fallback, audit logging), guardrails (prompt
injection, off-topic, PII redaction, hallucination/grounding checks), and
all 4 assessment scenarios end-to-end.

> **Status note:** the retrieval layer (ChromaDB + embeddings), the
> custom while-loop orchestrator, and the LangChain-wrapped LLM/embedding clients
> are a from-scratch re-platform of an earlier TF-IDF/hand-rolled-loop
> version. Every file compiles and the control flow has been traced by hand
> against all 4 scenarios, but `chromadb`/`langchain-*` could
> not be installed and executed in the environment this was written in (no
> network access). **Run `pytest tests/ -v` and `python3 -m run_demo`
> yourself before treating this as verified** — see "Known limitations" for
> the specific spots most likely to need a small fix (e.g. exact-rank
> assertions in `tests/test_retrieval.py`).

## LLM & embedding provider

The system is built against two small interfaces — `llm.client.LLMClient`
and `llm.embeddings.EmbeddingClient` — so the provider is swappable without
touching agent or retrieval logic:

- **`GeminiLLMClient` / `GeminiEmbeddingClient`** (primary) — used
  automatically when `GEMINI_API_KEY` is set. Both are thin wrappers around
  **LangChain's** `ChatGoogleGenerativeAI` and `GoogleGenerativeAIEmbeddings`
  (`langchain-google-genai`), not the bare `google-genai` SDK — so prompts
  are real LangChain `PromptTemplate`s (see `agents/base_agent.py`) and the
  model objects are standard `BaseChatModel`/embeddings interfaces.
  Chat model defaults to `gemini-2.5-flash` (`GEMINI_MODEL`); embeddings
  default to `gemini-embedding-001` (`GEMINI_EMBEDDING_MODEL`).
- **`MockLLMClient` / `MockEmbeddingClient`** (fallback) — deterministic
  stand-ins used automatically when no API key is configured.
  `MockLLMClient` is keyword/template-based; `MockEmbeddingClient` is a
  feature-hashing ("hashing trick") embedding — a real fixed-dimension
  vector ChromaDB can index and search, just not a semantic one. Together
  they let the whole system — agents, RAG (including the vector store and
  reranker), handover, guardrails, the test suite, `run_demo.py` — run with
  **zero secrets and zero network access**, which matters for
  grading/CI reproducibility.

Nothing else in the codebase needs to change to switch providers — see
`llm/client.get_llm_client()` and `llm/embeddings.get_embedding_client()`.

## Project structure

```
config/agents.yaml       agent system prompts, KB scoping, routing & handover rules (YAML, not hardcoded)
knowledge_base/           20 sample KB articles + ingestion script
models/schemas.py         typed Pydantic models (ConversationState, TurnState, HandoverPayload, AgentResponse, ...)
retrieval/                chunking, ChromaDB vector store, BM25 store, hybrid (RRF) retriever, LLM reranker, query rewriter
llm/client.py              LangChain-wrapped Gemini chat client + mock fallback, behind one shared interface
llm/embeddings.py          LangChain-wrapped Gemini embedding client + mock fallback
agents/                    TriageAgent, TechnicalSupportAgent, BillingAgent, EscalationAgent (+ BaseAgent)
handover/                  HandoverManager (protocol) + audit_log (JSONL audit trail)
orchestration/             agent_registry (config-driven factory) + orchestrator (LangGraph StateGraph)
guardrails/                input (prompt-injection/off-topic) + output (PII redaction/grounding check)
observability/logger.py    structured JSON logging with trace_id propagation
mock_data/customers.json   simulated billing/account records for the Billing Agent
api/main.py                 FastAPI REST interface
cli/main.py                 terminal chat interface
ui/app.py                   Streamlit web interface
tests/                     30 pytest tests
run_demo.py                runs all 4 assessment scenarios end-to-end
```

## Configuration & extensibility

Agent system prompts, KB category scoping, triage routing rules, and
cross-domain handover keywords all live in `config/agents.yaml` — none of it
is hardcoded in application logic. **Adding a new agent type doesn't
require touching orchestration code**: write a new class implementing
`agents.base_agent.BaseAgent`, add a block under `agents:` in the YAML
pointing at it, done (one caveat — see ARCHITECTURE.md — registering a
*brand-new* agent name also means adding it to the `AgentName` enum in
`models/schemas.py`, which is a one-line, non-orchestration change). Full
walkthrough in ARCHITECTURE.md.

## Known limitations

- **Not executed in this environment.** See the "Status note" above — the
  custom orchestrator/ChromaDB/LangChain rewrite has been traced by hand and compiles
  cleanly, but hasn't been run end to end here. Run the test suite first.
- `tests/test_retrieval.py` has one exact-top-1-rank assertion
  (`results[0].article_id == "KB-002"`) that's sensitive to scoring changes;
  with the new retrieval stack (semantic mock embeddings + BM25 + RRF + LLM
  reranking) the ranking math has changed and this is the single test most
  likely to need a tolerance adjustment.
- Conversation state, the handover audit log, the human-escalation queue,
  and the Chroma collection are local (in-memory / on-disk in `data/`) — fine
  for a single-process prototype, not for multi-replica production. See
  ARCHITECTURE.md.
- `MockLLMClient`'s intent classification and entity extraction, and
  `MockEmbeddingClient`'s feature-hashing vectors, are heuristic, not real
  NLU/semantics — good enough to deterministically exercise every code path,
  not a substitute for what the real Gemini-backed versions would do.
- PII redaction is regex-based (emails, phones, card-like digit runs) —
  adequate for this scope, not a substitute for a real PII detection model.
- No auth, multi-tenancy, or rate limiting on the API (explicitly out of
  scope per the assessment's "what not to worry about" section).

## Deployment

A `Dockerfile` is included. To deploy to a free-tier host (Render, Railway,
Fly.io):

1. Push this repo to GitHub.
2. Create a new Web Service from the repo on your host of choice; it will
   detect the `Dockerfile` automatically (or set the start command to
   `uvicorn api.main:app --host 0.0.0.0 --port $PORT`).
3. Set `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`,
   `GEMINI_EMBEDDING_MODEL`) in the host's environment variable settings if
   you want real LLM/embedding responses instead of the mock fallback.
4. The `/health` endpoint is a good target for the host's health check.
5. Make sure the host's filesystem allows writing to `data/` (Chroma's
   persistent index lives at `data/chroma/`) — most free-tier container
   hosts do by default, but ephemeral/read-only filesystems would need
   `data/` mounted as a volume.

> **Note on the live-URL requirement:** the steps above are what's needed to
> deploy this codebase to a free-tier host. Run `pytest tests/ -v` and
> `python3 -m run_demo` locally first to confirm everything passes in your
> environment before deploying — see the "Status note" above.

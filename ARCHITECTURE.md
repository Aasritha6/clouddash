# Architecture

## System overview

```mermaid
flowchart TD
    C[Customer message] --> IG[Input Guardrails<br/>prompt-injection / off-topic]
    IG -->|flagged| SafeReply[Fixed safe response]
    IG -->|clear| ENTRY{While-loop routing:<br/>conversation's current_agent}

    ENTRY --> TRI[Triage Agent]
    ENTRY --> TECH[Technical Support Agent]
    ENTRY --> BILL[Billing Agent]
    ENTRY --> ESC[Escalation Agent]

    TRI -->|action=handover| AH[apply_handover node]
    TECH -->|cross-domain detected / no KB match| AH
    BILL -->|cross-domain detected / refund over authority| AH
    AH -->|merge entities, log, route| TRI
    AH --> TECH
    AH --> BILL
    AH --> ESC

    TECH -->|RAG query| RET[Hybrid Retriever]
    BILL -->|RAG query| RET
    RET --> CHROMA[(ChromaDB<br/>HuggingFace embeddings)]
    RET --> BM25[BM25 store]
    RET -->|RRF fusion| RR[LLM Reranker<br/>+ metadata boost]
    RR --> KB[(20 KB articles)]

    TRI -->|action=respond| OG[Output Guardrails<br/>PII redaction / grounding check]
    TECH -->|action=respond| OG
    BILL -->|action=respond| OG
    ESC -->|action=respond| OG
    OG --> R[Response to customer]

    AH --> AUDIT[(handover_audit.jsonl)]
    IG --> TRACE[(trace_log.jsonl<br/>structured, trace_id-keyed)]
    ESC --> QUEUE[(human_queue.jsonl<br/>simulated ticket queue)]
```

The graph is orchestrated using a **manual while-loop state machine** (`orchestration/orchestrator.py`).
The orchestrator maintains the current state, manages transitions between agents using a while-loop,
handles handovers seamlessly, and enforces a strict hop limit to prevent infinite loops.

## Per-turn flow

1. **Input guardrails** screen the raw customer message (prompt injection,
   off-topic) before it reaches any agent, retriever, or the LLM proper.
   This is the graph's entry node.
2. A **conditional edge** routes to the conversation's `current_agent`
   (Triage for a new conversation).
3. Each agent node returns one `AgentResponse` with an `action`:
   `respond` (done), `handover` (cross-domain / routing decision), or
   `escalate` (can't or shouldn't resolve this).
4. On `handover`/`escalate`, a conditional edge sends the turn to the
   **`apply_handover` node**, which builds a `HandoverPayload` — merging
   entities so nothing already known is lost, logging to both the audit
   trail and the structured trace log — then routes back into the new
   target agent's node **on the same customer message**, so the customer is
   never asked to repeat themselves.
5. This repeats until an agent responds, or the manual hop limit is
   hit (see "Loop protection" below).
6. All agents that contributed in this turn are merged into one
   customer-facing reply at the **`output_guardrail` node**, clearly labeled
   per agent, so a multi-intent message (e.g. "fix my SSO issue, then
   upgrade my plan") shows both resolutions in one turn instead of dropping
   the first.
7. **Output guardrails** (PII redaction, hallucination/grounding check) run
   on the merged content before it's returned and logged. This is the
   graph's exit node.

## Design decisions & trade-offs

These are deliberate, stated choices, not oversights — flagged here so they
can be discussed directly in the live review.

**Orchestration: Manual while-loop.**
The system uses a bespoke while-loop for agent routing, providing simple,
transparent control flow. Each turn initiates a while loop where agents are
invoked until a response is generated. Bookkeeping of visited agents and
contributions lives in a `TurnState` object.

**Loop protection: Hand-rolled hop counter.** 
The implementation tracks a hop limit internally (`GRAPH_RECURSION_LIMIT`)
to bound the number of handovers per turn. If the limit is reached, it gracefully 
escalates the issue, ensuring the customer receives an answer rather than a loop or timeout.

**Fallback-on-agent-error is explicit, per invocation.**
Each agent handles its own exceptions. The orchestrator wraps `agent.handle()`
in a `try/except`, logs the failure, and synthesizes an `AgentResponse(action=ESCALATE, ...)` 
so one agent's bug can't crash a conversation.

**Vector store + embeddings: ChromaDB + HuggingFace embeddings (via LangChain),
not TF-IDF.** This is the literal core RAG requirement (Section 2.2): KB
chunks are embedded via `HuggingFaceEmbeddings`
(`langchain-huggingface`) and indexed into a persistent ChromaDB
collection (`retrieval/vector_store.py`). Chroma was chosen over
FAISS/Pinecone/Qdrant because it embeds in-process (no separate server to
run — matters for a take-home that needs to "just run" from a clone),
persists to disk in one line, and stores per-chunk metadata (category,
tags, `applies_to`) alongside vectors, which the reranking step needs and
which FAISS would require a hand-rolled side table for.

**Hybrid retrieval: ChromaDB (dense/semantic) + BM25 (sparse), fused via
Reciprocal Rank Fusion.** BM25 (`retrieval/bm25_store.py`) is kept
alongside the vector store because it tends to win on exact-term queries
(error codes, product names like "CloudWatch") where semantic similarity
can be diluted by document length. RRF — not a raw weighted-score blend —
fuses the two: cosine similarity (dense) and BM25 scores live on different,
incomparable scales, so blending raw scores would let whichever method
happens to produce larger numbers dominate. RRF instead combines *rank
positions*, which is scale-free.

**Reranking (bonus requirement): a real LLM relevance pass, not just
metadata heuristics.** `retrieval/reranker.py`'s `llm_rerank` sends the
RRF-fused shortlist to the LLM in one batched prompt, asking it to score
each candidate's relevance to the query 0-5 — a genuine cross-encoder-style
relevance judgment, distinct from the lexical/vector signals that produced
the candidate list. A cheap metadata boost (customer's known plan matching
a chunk's `applies_to`; tag overlap with already-extracted entities) is
applied after, as a secondary nudge. `MockLLMClient` implements the same
`TASK: RERANK` contract via lexical overlap scoring, so this stage is fully
exercised offline too.

**Chunking: one chunk per article, not fixed-size windows.** CloudDash KB
articles are short (60-150 words), single-topic how-tos/policies. Splitting
a 5-step fix into multiple chunks would fragment the procedure and hurt
retrieval precision, not help it. Sentence-based overflow splitting only
kicks in past 800 characters, for the rare longer article. A larger KB with
multi-page articles would warrant real paragraph/semantic chunking instead.

**LLM & embedding provider: Grok & HuggingFace via LangChain, deterministic mock
fallback — both behind one interface each.** `GrokLLMClient` wraps
LangChain's `ChatOpenAI` (pointed at xAI's API); `HuggingFaceEmbeddingClient` wraps
LangChain's `HuggingFaceEmbeddings`. Both activate automatically when
`XAI_API_KEY` is set (see README). With no key, `MockLLMClient` and
`MockEmbeddingClient` take over automatically. `MockLLMClient` is a
keyword/template heuristic; `MockEmbeddingClient` is a feature-hashing
("hashing trick") embedding — a real, deterministic, fixed-dimension vector
that ChromaDB can index and cosine-search over, just not a semantically
meaningful one (it can't catch true paraphrase the way a neural embedding
would, e.g. "can't log in" vs. "authentication failing"). Together they
make the whole system — agents, the vector store, BM25, the reranker,
handover, guardrails, the test suite, and `run_demo.py` — runnable with
**zero secrets and zero network access**, valuable for grading/CI, not just
local convenience.

**Routing tie-break + handover loop suppression.** The mock's keyword-based
intent classifier breaks ties (equal keyword-category scores) in favor of
resolving a reported support issue before billing — `"check on my SSO
issue, then I'd like to upgrade"` routes to Technical first. Separately,
because cross-domain detection re-scans the *raw* customer message on every
hop (not a structured "what's been resolved" tracker), a message that
genuinely contains both domains' keywords can otherwise ping-pong (Technical
hands to Billing; Billing's keyword scan still sees Technical's domain
mentioned in the same raw text; hands back). The orchestrator's routing logic
after each agent invocation (`_route_after_agent`) tracks which agents have
already been consulted *this turn* (`turn.visited`) and refuses to re-route
to one of them, ending the turn with whatever both agents have already
contributed instead of looping. A production system would track *resolved
sub-intents* structurally rather than re-scanning raw text — noted here as
a known simplification, not a hidden one.

**Refund authority pattern.** The Billing Agent's refund logic mirrors
KB-015's actual policy: a refund requires a *verified* charge (via the mock
account lookup) at or under a configured limit (`refund_auto_approve_limit`,
default $200); an explicit request for a manager, an unverifiable charge (no
matched account), or an amount over the limit all escalate rather than being
decided unilaterally by the agent. This is config-driven
(`config/agents.yaml`), not a hardcoded threshold.

**Hallucination/grounding check scope.** The output guardrail flags dollar
amounts/percentages in a response that don't appear in the citations the
response was supposedly grounded in. Facts verified through the mock
account lookup (e.g. a confirmed duplicate charge amount) are passed through
as a synthetic, non-displayed grounding chunk so a *correctly verified* fact
isn't mistaken for an *unverified* one — the check is about provenance, not
about whether a number happens to come from the KB specifically.

**Structured logging: JSONL files, not a managed observability platform.**
Every agent invocation, retrieval, guardrail check, and handover event is a
structured event carrying `trace_id = conversation_id`
(`observability/logger.py`), emitted to stdout as JSON and appended to
`data/trace_log.jsonl`; handovers additionally go to
`data/handover_audit.jsonl`. This reconstructs a full conversation timeline
with `grep`/`jq` with zero infrastructure. The integration point for
Langfuse/LangSmith/Phoenix is exactly `TraceLogger.log()` — nothing else in
the codebase would need to change to add a second sink there.

**Config-driven agent registry via dynamic import.**
`orchestration/agent_registry.py` reads `class_path` strings out of
`config/agents.yaml` and imports them — see "Adding a new agent" below.

**Account Management is folded into the Technical Support Agent, not a
separate fifth agent.** The assessment lists four required agents
(Triage, Technical Support, Billing, Escalation); Account Management
(SSO, RBAC, team management) is one of four customer-facing categories in
Section 1.1, not one of the four required agents in Section 2.1. It's
handled here as one of Technical Support's KB categories
(`kb_categories: [troubleshooting, api, account, faq]` in
`config/agents.yaml`) rather than a fifth agent, since access/SSO issues are
technical in nature and the KB content (KB-009 etc.) lives in the same
"account" category either way. Adding a dedicated `AccountAgent` later is a
one-class + one-config-block change (see "Adding a new agent" below) if
account volume ever warranted a specialist.

## Known limitations

- **Not yet executed end-to-end in this authoring environment.** The
  ChromaDB/LangChain-based retrieval and while-loop orchestration layers were
  written, syntax-checked (`python -m py_compile` on every file, clean), and
  traced by hand against all 4 assessment scenarios and the loop-protection/
  fallback paths — but `chromadb` and the `langchain-*`
  packages could not be installed in the sandbox this was authored in (no
  network access), so the actual `pytest` run and a live `run_demo.py`
  execution have not happened yet. Run them first. The single most likely
  fragile spot: `tests/test_retrieval.py`'s exact-top-1-rank assertion
  (`results[0].article_id == "KB-002"`), since the new retrieval stack's
  scoring (semantic mock embeddings + BM25 + RRF + LLM reranking) differs
  from the old TF-IDF+BM25 scoring the assertion was tuned against.
- **In-memory conversation state; on-disk Chroma/JSONL elsewhere.**
  `Orchestrator._conversations` is a plain dict; the audit log and human
  queue are append-only JSONL files; the Chroma collection persists to
  `data/chroma/`. This is correct for a single-process prototype and wrong
  for multi-replica production — the fix is a real store (Postgres/Redis for
  conversation state, a managed/hosted Chroma or another vector DB for
  retrieval) behind the same `get_conversation`/`start_conversation` and
  `HybridRetriever` interfaces.
- **Mock NLU is a heuristic, not a model; mock embeddings are hashed, not
  semantic.** Keyword scoring can be gamed or confused by phrasing that
  doesn't match its lexicon; feature-hashed embeddings catch token overlap,
  not paraphrase. Both are intentionally simple so they're auditable and
  deterministic for tests — neither is meant to represent production-quality
  NLU or semantic search.
- **PII redaction is regex-based** (emails, phone numbers, card-like digit
  runs) — a real deployment would use a dedicated PII detection
  model/service.
- **No auth, multi-tenancy, or rate limiting** on the API — explicitly out
  of scope per the assessment, but the first three things to add before any
  real traffic (see "evolving to production" below).
- **The "I'll also bring in X" handoff line can appear even when the
  handover is then suppressed as a loop** (see above) — cosmetic, not
  functional; the customer still gets both answers in one turn.

## Adding a new agent type (e.g. an `OnboardingAgent`)

No orchestration *logic* changes — graph wiring is generated from the
agent registry, not hand-listed. Two steps, plus one enum line:

1. **Write the class.** `agents/onboarding_agent.py`, implementing
   `agents.base_agent.BaseAgent.handle(state, message) -> AgentResponse`.
   It gets `self.llm`, `self.retriever`, and `self.config` for free from the
   base class.
2. **Register it in config.** Add a block under `agents:` in
   `config/agents.yaml`:

   ```yaml
   onboarding:
     class_path: agents.onboarding_agent.OnboardingAgent
     display_name: "Onboarding"
     system_prompt: |
       You help new CloudDash customers get their first integration set up...
     kb_categories: [faq, api]
     handover_keywords:
       billing: ["pricing", "trial expir"]
   ```

   Optionally point another agent's routing/handover map at it (e.g. add
   `general: onboarding` to `triage.routing`).
3. **Add the enum value.** `AgentName` in `models/schemas.py` needs an
   `ONBOARDING = "onboarding"` member — `orchestration/agent_registry.py`
   does `AgentName(key)` on every YAML key, so an unregistered name raises a
   `ValueError` at startup. This is the one honest exception to "no code
   changes": it's a single enum line, not orchestration logic, and the
   orchestrator needs zero edits since it
   routes using `self.agents`, which
   comes straight from the registry.

`orchestration/agent_registry.build_registry()` reads the YAML and
dynamically imports `class_path` — it has no list of agent types to extend.
`orchestration/orchestrator.py` handles any registered agent without modification.

## Evolving to production scale

- **Multi-tenancy**: namespace conversation state, the Chroma collection,
  and the mock customer DB by org/tenant ID; the retriever and agent
  registry would become per-tenant (or per-tenant-config) instances rather
  than process globals.
- **Rate limiting**: per-API-key limits at the FastAPI layer (mirroring
  KB-018's actual documented limits), plus per-conversation hop/cost caps
  beyond the existing LangGraph `recursion_limit` safety net.
- **Cost optimization**: cache query rewrites and retrieval results for
  repeated/similar questions; use a cheaper model for triage classification
  and a stronger one only for grounded generation; track token usage per
  agent invocation in the trace log (the `TraceLogger.log()` call site
  already has everything needed to add this — see `agent_invocation_end`).
  LangChain's `ChatGoogleGenerativeAI` responses carry usage metadata that
  could be threaded into the same log line with one extra field.
- **Monitoring**: point the existing `TraceLogger` sink at
  Langfuse/LangSmith/Phoenix in addition to (or instead of) the JSONL file.
  `LANGCHAIN_API_KEY`) for automatic per-node/per-edge traces without
  touching `TraceLogger` at all. Add latency and token-count fields to
  `agent_invocation_end` events; alert on `agent_error` and
  `handover_loop_suppressed` event rates as health signals.
- **Persistence**: replace the in-memory conversation dict and JSONL files
  with Postgres (conversation state, handover audit) and a real queue
  (human escalation tickets); replace the local ChromaDB `PersistentClient`
  with a hosted Chroma deployment or another managed vector DB — both
  behind the same interfaces (`Orchestrator.get_conversation`,
  `handover.audit_log`, `EscalationAgent`'s queue write,
  `HybridRetriever`/`ChromaVectorStore`), so the call sites don't change.
- **Checkpointing & multi-turn durability**: 
  The current design persists *conversation* state itself (`ConversationState`) and 
  re-feeds it in fresh each turn via `TurnState`, which is simple to reason about 
  for a single-turn-at-a-time chat API. A more advanced persistent state machine
  could let the orchestrator resume mid-turn after a process restart, which matters 
  more once handovers can involve real async work (e.g. an actual human-agent handoff, 
  not a simulated queue).

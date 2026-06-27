# ☁️ CloudDash Support: AI Multi-Agent Customer Support System

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-red)

A sophisticated, production-ready prototype for a multi-agent customer support system built for **CloudDash**, a cloud infrastructure monitoring SaaS. 

This system elegantly routes customer queries across specialized AI agents, leverages a hybrid Retrieval-Augmented Generation (RAG) pipeline for grounding, and enforces strict guardrails—all orchestrated via a transparent, custom while-loop state machine.

---

## ✨ Key Features

- **🤖 Multi-Agent Orchestration**: Four specialized agents (`Triage`, `Technical Support`, `Billing`, `Escalation`) collaborate over a shared conversation state.
- **📚 Advanced Hybrid RAG**: Combines semantic search (ChromaDB) with keyword matching (BM25) using Reciprocal Rank Fusion (RRF), topped with a real LLM reranking pass to ensure accurate grounding against a 20-article knowledge base.
- **🛡️ Enterprise Guardrails**: Strict input guardrails prevent prompt injection and off-topic queries, while output guardrails redact PII and verify hallucination/grounding.
- **🔄 Config-Driven Handovers**: Agent behavior, prompts, and routing logic are entirely driven by `config/agents.yaml`, allowing seamless addition of new agents without touching orchestration code.
- **🎨 Multiple Interfaces**: Includes a modern **Streamlit Web UI**, a **FastAPI REST backend**, and a **CLI** chat interface.
- **📊 Structured Observability**: Fully audited JSONL logging with trace IDs for compliance and debugging.

## 🚀 Quick Start

The system runs **out of the box with zero configuration** using deterministic mock LLM and embedding clients (no network or API keys required).

### 1. Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Real AI (Optional)
To use real Grok-powered agents and HuggingFace embeddings:
```bash
cp .env.example .env
# Edit .env and set your XAI_API_KEY
```

### 3. Run the Interfaces
You can interact with the system in three ways:

**🖥️ Streamlit Web UI (Recommended)**
```bash
streamlit run ui/app.py
```

**🌐 REST API**
```bash
uvicorn api.main:app --reload --port 8000
```
*API Docs available at `http://localhost:8000/docs`*

**💻 Terminal CLI**
```bash
python3 -m cli.main
```

### 4. Run Automated Tests & Scenarios
```bash
# Run the 30-test suite covering routing, RAG, guardrails, and handovers
pytest tests/ -v

# Run 4 end-to-end assessment scenarios programmatically
python3 -m run_demo
```

## 🏗️ Architecture & Codebase

The system is designed with extensibility and transparency in mind. Detailed architectural decisions (including the custom while-loop orchestrator, RAG design, and handover protocols) are documented in **[ARCHITECTURE.md](ARCHITECTURE.md)**.

### Directory Structure
```text
├── agents/             # Agent implementations (Triage, Technical, Billing, Escalation)
├── api/                # FastAPI REST interface
├── cli/                # Terminal chat interface
├── config/             # YAML configurations for prompts and routing rules
├── guardrails/         # Input (injection/off-topic) & Output (PII/hallucination) checks
├── handover/           # Handover protocol and audit logging
├── knowledge_base/     # 20 sample KB articles + ingestion scripts
├── llm/                # LangChain-wrapped Grok/HuggingFace clients + mock fallbacks
├── mock_data/          # Simulated DB (e.g., customer billing records)
├── models/             # Pydantic data schemas (ConversationState, TurnState, etc.)
├── observability/      # Structured JSON trace logging
├── orchestration/      # Custom while-loop state machine & agent registry
├── retrieval/          # ChromaDB, BM25, RRF, LLM reranking, and query rewriting
├── tests/              # 30 comprehensive pytest scenarios
└── ui/                 # Streamlit web application
```

## 🔌 Extensibility

Adding a new agent (e.g., `OnboardingAgent`) requires **one enum line, zero orchestration code changes**:
1. Create a class implementing `BaseAgent`.
2. Add the agent to `config/agents.yaml`.
3. Add the agent name to the `AgentName` Enum in `models/schemas.py` (the one enum line).

*See [ARCHITECTURE.md](ARCHITECTURE.md) for a full walkthrough.*

## ⚠️ Known Limitations
- **Primary Provider**: **Groq** via `ChatOpenAI` from `langchain-openai`. Models like `llama-3.3-70b-versatile` power all agent reasoning, tool usage, and guardrails.
- **Embeddings**: **HuggingFace** (`all-MiniLM-L6-v2`) via `langchain-huggingface` for high-quality local retrieval, removing the need for external embedding API keys.
- **Graceful Fallback**: The factories `get_llm_client()` and `get_embedding_client()` default to returning `MockLLMClient` and `MockEmbeddingClient` if `GROQ_API_KEY` is not present in the environment. This means the *entire* system can be tested offline, completely free, with deterministic responses.
- **PII Redaction**: Currently relies on regex heuristics (adequate for prototyping) rather than a dedicated NLP redaction model.
- **Mock NLU**: The fallback mock models use simple heuristics (keyword matching & feature hashing) for testing offline reproducibility.

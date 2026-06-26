"""Context-aware query rewriting.

Customers say things like "is it fixed?" or "and what about the price" that
mean nothing to a retriever in isolation. Before hitting the hybrid
retriever, we ask the LLM (or, in mock mode, a keyword-carry heuristic — see
llm/client.py) to rewrite the latest message into a standalone query using
the recent conversation history.
"""
from __future__ import annotations

from llm.client import LLMClient
from models.schemas import ConversationState


def rewrite_query(llm: LLMClient, state: ConversationState, new_message: str) -> str:
    history = state.history_text(max_turns=6)
    if not history.strip():
        return new_message

    prompt = (
        "TASK: REWRITE_QUERY\n"
        "Rewrite NEW_MESSAGE as a fully standalone search query for a support "
        "knowledge base, resolving pronouns and implicit references using "
        "HISTORY. Return ONLY the rewritten query, no preamble.\n"
        f"HISTORY: {history}\n"
        f"NEW_MESSAGE: {new_message}\n"
    )
    system = "You rewrite customer support messages into standalone search queries."
    rewritten = llm.complete(system, prompt, max_tokens=120).strip()
    return rewritten or new_message

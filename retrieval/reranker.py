"""Reranking stage — bonus requirement (assessment spec Section 2.2).

Two signals, applied in sequence on the RRF-fused candidate list:

1. **Relevance reranking (the real reranker)**: asks the LLM to score each
   candidate chunk's relevance to the query on a 0-5 scale, in a single
   batched prompt (one LLM call for the whole candidate set, not one call
   per chunk — keeps this affordable on the hot retrieval path). This is
   the actual "re-ranking step" the spec bonus asks for: a cross-encoder-
   style judgment of (query, chunk) relevance, distinct from the bag-of-
   tokens signal RRF already used to produce the candidate list.
2. **Metadata boost**: a small multiplicative nudge when the customer's
   known plan matches the chunk's `applies_to`, or when chunk tags overlap
   already-extracted entities. Cheap, deterministic, and complements (1)
   rather than replacing it — kept from the original implementation.

`MockLLMClient` (see llm/client.py) handles `TASK: RERANK` deterministically
via lexical overlap scoring, so this stage is fully exercised offline too.
"""
from __future__ import annotations

import re

from llm.client import LLMClient
from models.schemas import ExtractedEntities


def llm_rerank(
    llm: LLMClient, query: str, candidates: list[tuple[dict, float]], top_n: int = 8
) -> list[tuple[dict, float]]:
    """Re-scores the top `top_n` RRF candidates by LLM-judged relevance.

    Only the top `top_n` (not the full candidate pool) are sent to the LLM —
    reranking is meant to refine an already-decent shortlist, not replace
    first-stage retrieval, and keeping the prompt small keeps latency/cost
    bounded regardless of KB size.
    """
    if not candidates:
        return candidates

    shortlist = candidates[:top_n]
    rest = candidates[top_n:]

    prompt_lines = [
        "TASK: RERANK",
        f"QUERY: {query}",
        "For each CANDIDATE below, output its id and a relevance score from "
        "0 (irrelevant) to 5 (directly answers the query). Respond as one "
        "line per candidate, EXACTLY: <id>=<score>. No other text.",
    ]
    for chunk, _score in shortlist:
        snippet = chunk["content"][:200].replace("\n", " ")
        prompt_lines.append(f"CANDIDATE id={chunk['chunk_id']}: {chunk['title']} — {snippet}")
    prompt = "\n".join(prompt_lines)

    raw = llm.complete(
        "You are a relevance-ranking judge for a customer support knowledge base.",
        prompt,
        max_tokens=200,
    )
    scores = _parse_scores(raw, valid_ids={c["chunk_id"] for c, _ in shortlist})

    rescored = [(chunk, float(scores.get(chunk["chunk_id"], 0))) for chunk, _ in shortlist]
    rescored.sort(key=lambda pair: pair[1], reverse=True)
    return rescored + rest


def _parse_scores(raw: str, valid_ids: set[str]) -> dict[str, int]:
    scores: dict[str, int] = {}
    for line in raw.splitlines():
        match = re.match(r"\s*(\S+)\s*=\s*(\d)", line)
        if match and match.group(1) in valid_ids:
            scores[match.group(1)] = min(5, max(0, int(match.group(2))))
    return scores


def metadata_boost(
    candidates: list[tuple[dict, float]], entities: ExtractedEntities | None
) -> list[tuple[dict, float]]:
    if entities is None:
        return candidates
    boosted = []
    for chunk, score in candidates:
        adjusted = score
        if entities.plan and entities.plan.title() in chunk.get("applies_to", []):
            adjusted *= 1.15
        tag_overlap = set(t.lower() for t in chunk.get("tags", [])) & set(
            p.lower() for p in entities.product_refs
        )
        if tag_overlap:
            adjusted *= 1 + 0.1 * len(tag_overlap)
        boosted.append((chunk, adjusted))
    return sorted(boosted, key=lambda pair: pair[1], reverse=True)

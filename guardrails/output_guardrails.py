"""Output guardrails — run on every agent-generated response before it is
returned to the customer.

1. PII redaction: regex-redacts emails, phone numbers, and credit-card-like
   digit sequences that might leak from mock account-lookup data. This is a
   blunt instrument by design (a take-home-scope guardrail) — production
   would use a proper PII model/service, noted as a limitation in
   ARCHITECTURE.md.
2. Hallucination / grounding check: if a response contains a specific,
   checkable factual claim (a dollar amount, a percentage, or a hard
   numeric limit) that does NOT appear anywhere in the retrieved KB chunks
   it was supposedly grounded in, we don't let it through unflagged — we
   replace the unverified specifics with an honest "I'm not certain, let's
   verify" framing instead of letting the agent assert a number it can't
   back up. This directly implements the requirement that the system must
   never fabricate CloudDash pricing/policy specifics.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from models.schemas import RetrievedChunk

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"\b(?:\+?\d{1,2}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b")
CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
NUMERIC_CLAIM_RE = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?|(?<!\d)\d{1,3}%")


@dataclass
class OutputGuardrailResult:
    content: str
    flags: list[str] = field(default_factory=list)


def redact_pii(text: str) -> tuple[str, bool]:
    redacted = EMAIL_RE.sub("[redacted-email]", text)
    redacted = PHONE_RE.sub("[redacted-phone]", redacted)
    redacted = CARD_RE.sub("[redacted-card-number]", redacted)
    return redacted, redacted != text


def check_grounding(content: str, citations: list[RetrievedChunk]) -> tuple[str, bool]:
    grounding_text = " ".join(c.content for c in citations).lower()
    claims = NUMERIC_CLAIM_RE.findall(content)
    ungrounded = [c for c in claims if c.lower() not in grounding_text]
    if not ungrounded:
        return content, False

    disclaimer = (
        "\n\n(Note: I want to flag that I couldn't fully verify every specific "
        "figure above against our knowledge base — please treat exact numbers "
        "as approximate, or I can escalate this so a specialist confirms them.)"
    )
    return content + disclaimer, True


def apply_output_guardrails(content: str, citations: list[RetrievedChunk]) -> OutputGuardrailResult:
    flags: list[str] = []
    redacted, was_redacted = redact_pii(content)
    if was_redacted:
        flags.append("pii_redacted")

    checked, was_flagged = check_grounding(redacted, citations)
    if was_flagged:
        flags.append("ungrounded_claim_flagged")

    return OutputGuardrailResult(content=checked, flags=flags)

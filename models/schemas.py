"""Typed data models shared across the CloudDash multi-agent system.

Every module that crosses a boundary (agent <-> orchestrator, orchestrator <->
API, agent <-> agent during handover) speaks in these Pydantic models rather
than raw dicts. This is what lets us validate handover payloads, log
structured events, and keep "preserve entities across handover" testable.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str = "") -> str:
    return f"{prefix}{uuid.uuid4().hex[:12]}"


class IntentType(str, Enum):
    TECHNICAL = "technical"
    BILLING = "billing"
    ACCOUNT = "account"
    GENERAL = "general"
    UNKNOWN = "unknown"


class AgentName(str, Enum):
    TRIAGE = "triage"
    TECHNICAL = "technical_support"
    BILLING = "billing"
    ESCALATION = "escalation"
    HUMAN = "human"


class Sentiment(str, Enum):
    NEUTRAL = "neutral"
    FRUSTRATED = "frustrated"
    SATISFIED = "satisfied"


class Urgency(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Speaker(str, Enum):
    CUSTOMER = "customer"
    AGENT = "agent"
    SYSTEM = "system"


class Message(BaseModel):
    id: str = Field(default_factory=lambda: new_id("msg_"))
    speaker: Speaker
    agent_name: Optional[AgentName] = None
    content: str
    timestamp: str = Field(default_factory=now_iso)


class ExtractedEntities(BaseModel):
    """Entities accumulated about the customer/issue over the conversation.

    `merge` is the key operation for "no entity loss across handover": newly
    extracted, non-empty fields overwrite, everything else is preserved.
    """

    customer_id: Optional[str] = None
    plan: Optional[str] = None
    product_refs: list[str] = Field(default_factory=list)
    issue_type: Optional[str] = None
    sentiment: Sentiment = Sentiment.NEUTRAL
    urgency: Urgency = Urgency.LOW

    def merge(self, other: "ExtractedEntities") -> "ExtractedEntities":
        data = self.model_dump()
        new = other.model_dump()
        for key, value in new.items():
            if key == "product_refs":
                data["product_refs"] = sorted(set(data.get("product_refs", []) + (value or [])))
            elif key in ("sentiment", "urgency"):
                # Always take the latest read on sentiment/urgency.
                if value:
                    data[key] = value
            elif value:
                data[key] = value
        return ExtractedEntities(**data)


class RetrievedChunk(BaseModel):
    article_id: str
    title: str
    category: str
    content: str
    score: float


class AgentAction(str, Enum):
    RESPOND = "respond"
    HANDOVER = "handover"
    ESCALATE = "escalate"


class AgentResponse(BaseModel):
    agent_name: AgentName
    content: str
    citations: list[str] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    confidence: float = 0.5
    action: AgentAction = AgentAction.RESPOND
    handover_target: Optional[AgentName] = None
    handover_reason: Optional[str] = None
    entities: ExtractedEntities = Field(default_factory=ExtractedEntities)
    guardrail_flags: list[str] = Field(default_factory=list)


class HandoverStatus(str, Enum):
    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    FALLBACK = "fallback"


class HandoverPayload(BaseModel):
    handover_id: str = Field(default_factory=lambda: new_id("ho_"))
    conversation_id: str
    source_agent: AgentName
    target_agent: AgentName
    reason: str
    context_summary: str
    entities: ExtractedEntities
    status: HandoverStatus = HandoverStatus.PENDING
    timestamp: str = Field(default_factory=now_iso)


class ConversationStatus(str, Enum):
    OPEN = "open"
    RESOLVED = "resolved"
    ESCALATED = "escalated"


class ConversationState(BaseModel):
    conversation_id: str = Field(default_factory=lambda: new_id("conv_"))
    messages: list[Message] = Field(default_factory=list)
    current_agent: AgentName = AgentName.TRIAGE
    entities: ExtractedEntities = Field(default_factory=ExtractedEntities)
    status: ConversationStatus = ConversationStatus.OPEN
    handover_history: list[HandoverPayload] = Field(default_factory=list)
    created_at: str = Field(default_factory=now_iso)
    updated_at: str = Field(default_factory=now_iso)

    def add_message(
        self, speaker: Speaker, content: str, agent_name: Optional[AgentName] = None
    ) -> Message:
        msg = Message(speaker=speaker, content=content, agent_name=agent_name)
        self.messages.append(msg)
        self.updated_at = now_iso()
        return msg

    def history_text(self, max_turns: int = 12) -> str:
        recent = self.messages[-max_turns:]
        lines = []
        for m in recent:
            who = m.agent_name.value if m.agent_name else m.speaker.value
            lines.append(f"{who}: {m.content}")
        return "\n".join(lines)

    def last_customer_message(self) -> Optional[str]:
        for m in reversed(self.messages):
            if m.speaker == Speaker.CUSTOMER:
                return m.content
        return None


class KBArticle(BaseModel):
    id: str
    title: str
    category: str
    tags: list[str] = Field(default_factory=list)
    content: str
    last_updated: str
    applies_to: list[str] = Field(default_factory=list)


class TraceEvent(BaseModel):
    """A single structured log line. Every event for a conversation shares
    `trace_id` so logs can be reconstructed into one end-to-end timeline."""

    trace_id: str
    event_type: str
    agent: Optional[str] = None
    detail: dict = Field(default_factory=dict)
    timestamp: str = Field(default_factory=now_iso)


class TurnState(BaseModel):
    """Turn-scoped state that flows through the LangGraph for a single
    `send_message` call.

    Deliberately separate from `ConversationState` (which is the durable,
    cross-turn record persisted in the orchestrator and returned by the
    API): `ConversationState` is *for* a turn, but the routing-loop
    bookkeeping (which agents has this turn visited, what has each
    contributed so far) only matters within one turn and would otherwise
    have to be reset-and-cleaned-up on every call. LangGraph nodes read
    `conversation` and `message`, append to `contributions`/`visited`, and
    set `next_agent`/`final_response` to drive conditional edges.
    """

    model_config = {"arbitrary_types_allowed": True}

    conversation: ConversationState
    message: str
    next_agent: AgentName = AgentName.TRIAGE
    contributions: list[AgentResponse] = Field(default_factory=list)
    visited: list[AgentName] = Field(default_factory=list)
    final_response: Optional[AgentResponse] = None
    blocked: bool = False
    blocked_response: Optional[AgentResponse] = None

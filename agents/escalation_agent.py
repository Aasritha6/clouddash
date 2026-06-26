"""Escalation Agent.

Terminal node for anything the AI agents can't or shouldn't resolve on their
own. Packages the full conversation context into a ticket on a simulated
human-handoff queue (`data/human_queue.jsonl` — stands in for "create a
ticket in Zendesk/Intercom" in a real deployment), classifies priority from
entities already extracted upstream (sentiment/urgency — not re-derived,
since triage/billing already captured them), and confirms the handoff back
to the customer without asking them to repeat anything.
"""
from __future__ import annotations

import json
from pathlib import Path

from agents.base_agent import BaseAgent
from models.schemas import AgentAction, AgentName, AgentResponse, ConversationState, Sentiment, Urgency

QUEUE_PATH = Path(__file__).parent.parent / "data" / "human_queue.jsonl"


class EscalationAgent(BaseAgent):
    name = AgentName.ESCALATION

    def handle(self, state: ConversationState, message: str) -> AgentResponse:
        summary = self._summarize(state)
        priority = self._priority(state)
        ticket = {
            "conversation_id": state.conversation_id,
            "summary": summary,
            "priority": priority,
            "entities": state.entities.model_dump(),
            "last_message": message,
            "handover_chain": [h.target_agent.value for h in state.handover_history],
        }
        QUEUE_PATH.parent.mkdir(exist_ok=True)
        with QUEUE_PATH.open("a") as f:
            f.write(json.dumps(ticket) + "\n")

        content = (
            f"This has been escalated to a human specialist (priority: {priority}). "
            f"They'll receive the full conversation context, so you won't need to "
            f"repeat anything. Handoff summary: {summary}"
        )
        return AgentResponse(
            agent_name=self.name,
            content=content,
            action=AgentAction.RESPOND,
            entities=state.entities,
            confidence=1.0,
        )

    def _summarize(self, state: ConversationState) -> str:
        prompt = (
            "TASK: SUMMARIZE\n"
            "Summarize this support conversation in 1-2 sentences for a human "
            "agent who has not seen it, covering the core issue and what's been "
            "tried so far.\n"
            f"HISTORY: {state.history_text(max_turns=20)}\n"
        )
        return self.llm.complete(self.system_prompt, prompt, max_tokens=150).strip()

    @staticmethod
    def _priority(state: ConversationState) -> str:
        if state.entities.urgency == Urgency.HIGH:
            return "high"
        if state.entities.sentiment == Sentiment.FRUSTRATED or state.entities.urgency == Urgency.MEDIUM:
            return "medium"
        return "low"

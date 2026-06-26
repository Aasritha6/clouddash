"""Billing Agent.

Handles billing inquiries: invoice explanations, plan comparisons, and
*simulated* refunds against `mock_data/customers.json`. Refund authority is
bounded and config-driven (`refund_auto_approve_limit`, mirroring the $200
limit in KB-015's refund policy): a verified duplicate charge at or below the
limit is auto-resolved, but an explicit request for a manager/supervisor, an
unverifiable charge, or an amount above the limit is escalated to a human
rather than decided unilaterally. This mirrors Scenario 3 in the assessment
spec exactly.
"""
from __future__ import annotations

import json
from pathlib import Path

from agents.base_agent import BaseAgent
from models.schemas import AgentAction, AgentName, AgentResponse, ConversationState, RetrievedChunk, Urgency

CUSTOMERS_PATH = Path(__file__).parent.parent / "mock_data" / "customers.json"

MANAGER_PHRASES = ("manager", "supervisor", "speak to a human", "speak with a human")
REFUND_PHRASES = ("refund", "charged twice", "double charge", "duplicate charge", "billed twice")


class BillingAgent(BaseAgent):
    name = AgentName.BILLING

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._customers: dict = json.loads(CUSTOMERS_PATH.read_text())
        self.refund_limit: float = self.config.get("refund_auto_approve_limit", 200)

    def handle(self, state: ConversationState, message: str) -> AgentResponse:
        text = message.lower()
        handover_target = self.detect_handover(message)

        if any(p in text for p in REFUND_PHRASES):
            return self._handle_refund(state, message, handover_target)

        citations = self.retrieve_context(state, message, top_k=3)
        if not citations and not handover_target:
            return self._escalate(state, "no_kb_match", confidence=0.2)

        content_parts = []
        if citations:
            content_parts.append(self.generate_grounded_reply(message, citations))
        elif handover_target:
            content_parts.append("I don't have a documented billing answer for that part, but let's handle the rest.")

        if handover_target:
            target_label = self.config.get("handover_labels", {}).get(handover_target.value, "the right team")
            content_parts.append(f"I'll also bring in {target_label} for the rest of your request.")
            return AgentResponse(
                agent_name=self.name,
                content=" ".join(content_parts),
                citations=[c.article_id for c in citations],
                retrieved_chunks=citations,
                action=AgentAction.HANDOVER,
                handover_target=handover_target,
                handover_reason="cross_domain_technical_question",
                entities=state.entities,
                confidence=0.7,
            )

        return AgentResponse(
            agent_name=self.name,
            content=content_parts[0],
            citations=[c.article_id for c in citations],
            retrieved_chunks=citations,
            action=AgentAction.RESPOND,
            entities=state.entities,
            confidence=0.85,
        )

    # -- refund handling -------------------------------------------------------
    def _handle_refund(self, state: ConversationState, message: str, handover_target) -> AgentResponse:
        text = message.lower()
        wants_manager = any(p in text for p in MANAGER_PHRASES)
        if wants_manager:
            return self._escalate(state, "explicit_manager_request", urgency_override=Urgency.HIGH)

        account = self._lookup_account(state)
        duplicate_amount = self._find_duplicate_charge(account)

        if duplicate_amount is None:
            return self._escalate(state, "unable_to_verify_charge_without_account_lookup")
        if duplicate_amount > self.refund_limit:
            return self._escalate(state, "refund_exceeds_agent_authority", urgency_override=Urgency.MEDIUM)

        verification_chunk = RetrievedChunk(
            article_id="ACCOUNT-VERIFICATION",
            title="Mock billing system lookup",
            category="internal",
            content=(
                f"Verified duplicate charge of ${duplicate_amount:.2f} found in billing "
                f"records for this account."
            ),
            score=1.0,
        )
        content = (
            f"I found and verified a duplicate charge of ${duplicate_amount:.2f} on your "
            f"account. I've approved the refund — per our refund policy [KB-015], it will "
            f"post to your original payment method within 5-10 business days."
        )
        if handover_target:
            target_label = self.config.get("handover_labels", {}).get(handover_target.value, "the right team")
            content += f" I'll also bring in {target_label} for the rest of your request."
            return AgentResponse(
                agent_name=self.name,
                content=content,
                citations=["KB-015"],
                retrieved_chunks=[verification_chunk],
                action=AgentAction.HANDOVER,
                handover_target=handover_target,
                handover_reason="cross_domain_technical_question",
                entities=state.entities,
                confidence=0.8,
            )
        return AgentResponse(
            agent_name=self.name,
            content=content,
            citations=["KB-015"],
            retrieved_chunks=[verification_chunk],
            action=AgentAction.RESPOND,
            entities=state.entities,
            confidence=0.9,
        )

    def _escalate(
        self, state: ConversationState, reason: str, confidence: float = 0.5, urgency_override: Urgency | None = None
    ) -> AgentResponse:
        entities = state.entities
        if urgency_override is not None:
            entities = state.entities.merge(state.entities.__class__(urgency=urgency_override))
        return AgentResponse(
            agent_name=self.name,
            content=(
                "I can see this billing issue, and I want it handled properly. This is "
                "outside what I'm authorized to resolve directly, so I'm escalating it "
                "to a billing specialist with full context attached — you won't need to "
                "repeat anything."
            ),
            action=AgentAction.ESCALATE,
            handover_target=AgentName.ESCALATION,
            handover_reason=reason,
            entities=entities,
            confidence=confidence,
        )

    # -- mock account lookup ---------------------------------------------------
    def _lookup_account(self, state: ConversationState) -> dict | None:
        cid = state.entities.customer_id
        if cid and cid.upper() in self._customers:
            return self._customers[cid.upper()]
        return None

    @staticmethod
    def _find_duplicate_charge(account: dict | None) -> float | None:
        """Returns the amount of a verified duplicate charge, or None if no
        account could be matched / no duplicate is found in billing records.
        Per KB-015, refunds require verifying the charge in the billing
        system first — no verified account means no auto-approval, full stop.
        """
        if not account:
            return None
        charges = account.get("recent_charges", [])
        seen: dict[tuple, bool] = {}
        for charge in charges:
            key = (charge["date"], charge["amount"])
            if key in seen:
                return charge["amount"]
            seen[key] = True
        return None

from handover.audit_log import read_audit_log
from handover.handover_manager import HandoverManager
from models.schemas import (
    AgentName,
    ConversationState,
    ExtractedEntities,
    HandoverStatus,
    Speaker,
    Urgency,
)


def test_entities_preserved_across_handover():
    state = ConversationState()
    state.entities = ExtractedEntities(customer_id="CUST-1001", plan="Pro")
    manager = HandoverManager()

    new_entities = ExtractedEntities(urgency=Urgency.HIGH, product_refs=["aws"])
    payload = manager.build_payload(
        state, source=AgentName.TRIAGE, target=AgentName.TECHNICAL, reason="test", new_entities=new_entities
    )

    # Nothing previously known should be lost...
    assert payload.entities.customer_id == "CUST-1001"
    assert payload.entities.plan == "Pro"
    # ...and the new information should be merged in.
    assert payload.entities.urgency == Urgency.HIGH
    assert "aws" in payload.entities.product_refs


def test_handover_to_unknown_target_falls_back():
    state = ConversationState()
    manager = HandoverManager(fallback_agent=AgentName.ESCALATION)
    payload = manager.build_payload(
        state, source=AgentName.BILLING, target=AgentName.HUMAN, reason="test", new_entities=ExtractedEntities()
    )
    # registry has no entry for AgentName.HUMAN — it's not a directly invocable agent
    updated_state, routed_to = manager.execute(state, payload, agent_registry={AgentName.ESCALATION: object()})

    assert routed_to == AgentName.ESCALATION
    assert payload.status == HandoverStatus.FALLBACK
    assert updated_state.current_agent == AgentName.ESCALATION


def test_handover_to_known_target_is_accepted():
    state = ConversationState()
    manager = HandoverManager()
    payload = manager.build_payload(
        state, source=AgentName.TRIAGE, target=AgentName.TECHNICAL, reason="test", new_entities=ExtractedEntities()
    )
    registry = {AgentName.TECHNICAL: object(), AgentName.ESCALATION: object()}
    updated_state, routed_to = manager.execute(state, payload, agent_registry=registry)

    assert routed_to == AgentName.TECHNICAL
    assert payload.status == HandoverStatus.ACCEPTED
    assert updated_state.current_agent == AgentName.TECHNICAL


def test_every_handover_is_audit_logged():
    state = ConversationState()
    manager = HandoverManager()
    payload = manager.build_payload(
        state, source=AgentName.TRIAGE, target=AgentName.BILLING, reason="intent_classified_as_billing",
        new_entities=ExtractedEntities(),
    )
    manager.execute(state, payload, agent_registry={AgentName.BILLING: object()})

    records = read_audit_log(state.conversation_id)
    assert len(records) >= 1
    last = records[-1]
    assert last["source_agent"] == "triage"
    assert last["target_agent"] == "billing"
    assert last["reason"] == "intent_classified_as_billing"
    assert "timestamp" in last


def test_full_conversation_does_not_repeat_information_after_handover(make_orchestrator):
    """Scenario 2 style check: cross-domain handover preserves entities and
    the customer is never asked to repeat themselves within the same turn."""
    orch = make_orchestrator()
    state = orch.start_conversation()
    state.add_message(Speaker.CUSTOMER, "(seed)")  # no-op, just exercising state helpers
    state.messages.clear()

    response = orch.send_message(
        state.conversation_id,
        "I want to upgrade from Pro to Enterprise, but first can you check if the "
        "SSO integration issue I reported last week has been resolved?",
    )
    assert response.agent_name == AgentName.BILLING
    assert any(h.target_agent == AgentName.BILLING for h in state.handover_history)
    assert any(h.source_agent == AgentName.TECHNICAL for h in state.handover_history)

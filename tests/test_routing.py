from models.schemas import AgentName
from orchestration.agent_registry import build_registry, load_config


def _triage(llm):
    config = load_config()
    registry = build_registry(llm, retriever=None, config=config)
    return registry[AgentName.TRIAGE]


def test_technical_query_classified_as_technical(llm):
    triage = _triage(llm)
    intent = triage._classify_intent("My alerts stopped firing after an integration error")
    assert intent == "technical"


def test_billing_query_classified_as_billing(llm):
    triage = _triage(llm)
    intent = triage._classify_intent("I want to dispute a charge on my last invoice")
    assert intent == "billing"


def test_mixed_intent_prioritizes_technical_over_billing(llm):
    triage = _triage(llm)
    # "integration" (technical), "sso" (account), "billing" (billing) each
    # score exactly 1 — a genuine 3-way tie, which is what the tie-break
    # rule (resolve a reported issue before billing) is meant to resolve.
    intent = triage._classify_intent(
        "Can you check on my SSO integration issue, then help me with billing?"
    )
    assert intent == "technical"


def test_routing_config_maps_intents_to_known_agents():
    config = load_config()
    routing = config["agents"]["triage"]["routing"]
    valid_agents = set(config["agents"].keys()) | {"human"}
    for intent, target in routing.items():
        assert target in valid_agents, (
            f"routing target '{target}' for intent '{intent}' is not a configured agent"
        )


def test_entity_extraction_picks_up_plan_and_urgency(llm):
    triage = _triage(llm)
    entities = triage._extract_entities("I'm on the Enterprise plan and need this fixed immediately")
    assert entities.plan.lower() == "enterprise"
    assert entities.urgency.value == "high"

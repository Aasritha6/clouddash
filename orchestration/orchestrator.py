"""Orchestrator — manual while-loop state machine.

Re-platformed from LangGraph back to a bespoke while-loop router based on
user requirements.

- **One turn = one while loop**: input guardrails screen the raw message; 
  agents run until one responds (or hands over), multi-agent contributions
  in a turn are merged into one labeled reply; output guardrails run on the
  merged content before it's returned and logged.
- **Hop limit**: `GRAPH_RECURSION_LIMIT` is enforced manually to prevent 
  infinite handover loops.
- **Fallback-on-agent-error**: Explicit per-node wrapping of each agent's 
  `.handle()`.
- **Entity-merge-on-handover**: Unchanged.
"""
from __future__ import annotations

import logging
from typing import Optional

from agents.base_agent import BaseAgent
from guardrails.input_guardrails import check_input
from guardrails.output_guardrails import apply_output_guardrails
from handover.handover_manager import HandoverManager
from llm.client import LLMClient
from models.schemas import (
    AgentAction,
    AgentName,
    AgentResponse,
    ConversationState,
    ConversationStatus,
    Speaker,
    TurnState,
)
from observability.logger import trace_logger
from orchestration.agent_registry import build_registry, load_config
from retrieval.hybrid_retriever import HybridRetriever

logger = logging.getLogger("clouddash.orchestrator")

# Maximum number of agent hops (handovers) allowed per turn.
GRAPH_RECURSION_LIMIT = 12


class Orchestrator:
    def __init__(self, llm: LLMClient, retriever: HybridRetriever):
        self.llm = llm
        self.retriever = retriever
        self.config = load_config()
        self.agents: dict[AgentName, BaseAgent] = build_registry(llm, retriever, self.config)
        self.display_names: dict[AgentName, str] = {
            AgentName(key): cfg.get("display_name", key)
            for key, cfg in self.config.get("agents", {}).items()
        }
        fallback = AgentName(self.config.get("routing_defaults", {}).get("fallback_agent", "escalation"))
        self.handover_manager = HandoverManager(fallback_agent=fallback)
        self._conversations: dict[str, ConversationState] = {}

    # -- conversation lifecycle ----------------------------------------------
    def start_conversation(self) -> ConversationState:
        state = ConversationState()
        self._conversations[state.conversation_id] = state
        trace_logger.log(state.conversation_id, "conversation_started")
        return state

    def get_conversation(self, conversation_id: str) -> Optional[ConversationState]:
        return self._conversations.get(conversation_id)

    def list_conversation_ids(self) -> list[str]:
        return list(self._conversations.keys())

    # -- main entry point ------------------------------------------------------
    def send_message(self, conversation_id: str, message: str) -> AgentResponse:
        state = self._conversations.get(conversation_id)
        if state is None:
            raise KeyError(f"Unknown conversation_id: {conversation_id}")

        turn = TurnState(conversation=state, message=message, next_agent=state.current_agent)

        # 1. Input Guardrail
        guard_result = self._node_input_guardrail(turn)
        if guard_result.get("blocked"):
            response = guard_result["blocked_response"]
            state.add_message(Speaker.AGENT, response.content, agent_name=response.agent_name)
            return response

        # 2. Agent Routing Loop
        hops = 0
        final_response: Optional[AgentResponse] = None

        while hops < GRAPH_RECURSION_LIMIT:
            hops += 1
            
            # Invoke current agent
            agent_result = self._invoke_agent(turn, turn.next_agent)
            turn.contributions = agent_result["contributions"]
            turn.visited = agent_result["visited"]

            # Route after agent
            route = self._route_after_agent(turn)
            if route == "respond":
                # 3. Output Guardrail
                out_result = self._node_output_guardrail(turn)
                final_response = out_result["final_response"]
                break
            elif route == "handover":
                handover_result = self._node_apply_handover(turn)
                turn.next_agent = handover_result["next_agent"]

        # Handle max hops exceeded
        if final_response is None:
            trace_logger.log(state.conversation_id, "max_hops_exceeded")
            final_response = AgentResponse(
                agent_name=AgentName.ESCALATION,
                content="This needs a closer look from a specialist — escalating now.",
                action=AgentAction.RESPOND,
                entities=state.entities,
            )

        state.add_message(Speaker.AGENT, final_response.content, agent_name=final_response.agent_name)
        if final_response.agent_name == AgentName.ESCALATION and final_response.action == AgentAction.RESPOND:
            state.status = ConversationStatus.ESCALATED
            
        return final_response

    # -- nodes --------------------------------------------------------------
    def _node_input_guardrail(self, turn: TurnState) -> dict:
        state = turn.conversation
        guard = check_input(self.llm, turn.message)
        trace_logger.log(state.conversation_id, "input_guardrail", flag=guard.flag, passed=guard.passed)
        state.add_message(Speaker.CUSTOMER, turn.message)

        if not guard.passed:
            blocked_response = AgentResponse(
                agent_name=state.current_agent,
                content=guard.safe_response or "I can't process that message.",
                guardrail_flags=[guard.flag] if guard.flag else [],
            )
            return {"blocked": True, "blocked_response": blocked_response}
        return {}

    def _invoke_agent(self, turn: TurnState, agent_name: AgentName) -> dict:
        state = turn.conversation
        agent = self.agents[agent_name]

        trace_logger.log(state.conversation_id, "agent_invocation_start", agent=agent_name.value)
        try:
            response = agent.handle(state, turn.message)
        except Exception as exc:  # noqa: BLE001 — an agent bug must never crash a conversation
            logger.exception("Agent %s raised during handle()", agent_name.value)
            trace_logger.log(
                state.conversation_id, "agent_error", agent=agent_name.value, error=str(exc)
            )
            response = AgentResponse(
                agent_name=agent_name,
                content="",
                action=AgentAction.ESCALATE,
                handover_target=self.handover_manager.fallback_agent,
                handover_reason="agent_runtime_error",
                entities=state.entities,
            )

        trace_logger.log(
            state.conversation_id,
            "agent_invocation_end",
            agent=agent_name.value,
            action=response.action.value,
            citations=response.citations,
        )
        return {
            "contributions": turn.contributions + [response],
            "visited": turn.visited + [agent_name],
        }

    def _node_apply_handover(self, turn: TurnState) -> dict:
        state = turn.conversation
        last = turn.contributions[-1]
        target = last.handover_target or self.handover_manager.fallback_agent

        payload = self.handover_manager.build_payload(
            state,
            source=last.agent_name,
            target=target,
            reason=last.handover_reason or "unspecified",
            new_entities=last.entities,
        )
        state, routed_to = self.handover_manager.execute(state, payload, self.agents)
        return {"next_agent": routed_to}

    def _node_output_guardrail(self, turn: TurnState) -> dict:
        merged = self._merge_contributions(turn.contributions)
        guarded = apply_output_guardrails(merged.content, citations=merged.retrieved_chunks)
        merged.content = guarded.content
        merged.guardrail_flags = sorted(set(merged.guardrail_flags) | set(guarded.flags))
        turn.conversation.current_agent = merged.agent_name
        return {"final_response": merged}

    # -- routing -------------------------------------------------------------
    def _route_after_agent(self, turn: TurnState) -> str:
        last = turn.contributions[-1]
        if last.action == AgentAction.RESPOND:
            return "respond"

        target = last.handover_target or self.handover_manager.fallback_agent
        if target in turn.visited:
            # Cross-domain detection re-scans the raw customer message on
            # every hop, so a message that mentions both domains' keywords
            # can otherwise ping-pong (A hands to B, B's keyword scan still
            # sees A's domain mentioned, hands back to A...). Both agents
            # have already contributed what they can to this message, so
            # stop here instead of looping — a production system would
            # track *resolved sub-intents* rather than re-scanning raw text.
            trace_logger.log(
                turn.conversation.conversation_id,
                "handover_loop_suppressed",
                agent=last.agent_name.value,
                target=target.value,
            )
            return "respond"
        return "handover"

    def _merge_contributions(self, contributions: list[AgentResponse]) -> AgentResponse:
        if len(contributions) == 1:
            return contributions[0]

        parts, citations, chunks, flags = [], [], [], []
        for resp in contributions:
            if resp.content:
                label = self.display_names.get(resp.agent_name, resp.agent_name.value)
                parts.append(f"[{label}] {resp.content}")
            citations.extend(resp.citations)
            chunks.extend(resp.retrieved_chunks)
            flags.extend(resp.guardrail_flags)

        final = contributions[-1]
        return AgentResponse(
            agent_name=final.agent_name,
            content="\n\n".join(parts),
            citations=sorted(set(citations)),
            retrieved_chunks=chunks,
            confidence=final.confidence,
            action=AgentAction.RESPOND,
            entities=final.entities,
            guardrail_flags=sorted(set(flags)),
        )

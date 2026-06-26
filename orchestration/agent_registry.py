"""Agent registry — builds agent instances from `config/agents.yaml`.

This is the one piece of factory code in the system, and it's intentionally
generic: it reads a `class_path` string from YAML and imports it. Adding a
new agent type (e.g. an `OnboardingAgent`) means:

    1. write agents/onboarding_agent.py implementing BaseAgent
    2. add a YAML block under `agents:` with its class_path, system_prompt,
       kb_categories, routing/handover rules, etc.

Nothing in this file or orchestration/orchestrator.py needs to change.
"""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Optional

import yaml

from agents.base_agent import BaseAgent
from llm.client import LLMClient
from models.schemas import AgentName
from retrieval.hybrid_retriever import HybridRetriever

CONFIG_PATH = Path(__file__).parent.parent / "config" / "agents.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(path.read_text())


def _import_class(class_path: str):
    module_path, class_name = class_path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def build_registry(
    llm: LLMClient,
    retriever: Optional[HybridRetriever],
    config: Optional[dict] = None,
) -> dict[AgentName, BaseAgent]:
    config = config or load_config()
    registry: dict[AgentName, BaseAgent] = {}
    for key, agent_cfg in config.get("agents", {}).items():
        agent_cls = _import_class(agent_cfg["class_path"])
        registry[AgentName(key)] = agent_cls(agent_cfg, llm, retriever)
    return registry

"""
State definition and custom reducers for the LangGraph research agent.

In LangGraph, every node receives the shared `AgentState` dictionary and returns
a partial dictionary of updates. Fields annotated with a reducer function merge
new values into existing state rather than overwriting them.
"""

from typing import Annotated, Any, Optional, TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


def _merge_unique_dicts(
    existing: Optional[list[dict[str, Any]]],
    incoming: Optional[list[dict[str, Any]]],
    key_field: str,
) -> list[dict[str, Any]]:
    """Append items whose `key_field` is not already present."""
    result = list(existing or [])
    seen = {item.get(key_field) for item in result if item.get(key_field)}
    for item in incoming or []:
        key = item.get(key_field)
        if key and key not in seen:
            seen.add(key)
            result.append(item)
    return result


def merge_findings(
    existing: Optional[list[dict[str, Any]]],
    incoming: Optional[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Reducer that accumulates unique research findings across steps and turns."""
    return _merge_unique_dicts(existing, incoming, key_field="finding_id")


def merge_sources(
    existing: Optional[list[dict[str, Any]]],
    incoming: Optional[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Reducer that keeps a deduplicated list of cited sources across turns."""
    return _merge_unique_dicts(existing, incoming, key_field="source_id")


class AgentState(TypedDict):
    """Shared state passed between all nodes in the research graph."""

    # Full conversation history (user, assistant, and tool messages).
    # `add_messages` automatically appends new messages and updates by ID.
    messages: Annotated[list[AnyMessage], add_messages]

    # Current research topic (remembered across follow-up turns).
    research_topic: str

    # Step-by-step research plan created by the planner node.
    research_plan: list[str]

    # Whether the current user turn needs fresh tool-based research.
    needs_research: bool

    # Structured evidence collected from tools, persisted across turns.
    findings: Annotated[list[dict[str, Any]], merge_findings]

    # Deduplicated sources referenced by findings, persisted across turns.
    sources: Annotated[list[dict[str, Any]], merge_sources]

    # Safeguard counter for researcher <-> tools loop within a single turn.
    tool_iterations: int

    # Non-empty when an input, tool, or LLM error occurs (triggers error_handler).
    error: Optional[str]

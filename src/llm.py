"""
LLM factory and offline Demo LLM for the LangGraph research agent.

Supports:
1. Real Google Gemini via `langchain-google-genai` (requires `GOOGLE_API_KEY` in `.env`).
2. `DemoResearchLLM` — a deterministic offline mock LLM that emits real LangChain
   `tool_calls` so beginners, CI tests, and offline demos can exercise the full
   LangGraph workflow without spending API quota.
"""

import json
import os
import re
from pathlib import Path
from typing import Any, Optional
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")


class MissingAPIKeyError(RuntimeError):
    """Raised when live Gemini mode is requested without a valid GOOGLE_API_KEY."""


class DemoResearchLLM:
    """
    Deterministic mock LLM that implements `.bind_tools()` and `.invoke()`.

    It inspects the system prompt role (`PLANNER`, `RESEARCHER`, or `RESPONDER`)
    and produces realistic outputs, including multi-step `tool_calls`.
    """

    def __init__(self, bound_tools: Optional[list[Any]] = None) -> None:
        self.bound_tools = bound_tools or []

    def bind_tools(self, tools: list[Any]) -> "DemoResearchLLM":
        """Return a copy of the mock LLM aware of the bound tools."""
        return DemoResearchLLM(bound_tools=tools)

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        """Route mock behavior based on which graph node is calling."""
        system_text = ""
        for msg in messages:
            if isinstance(msg, SystemMessage):
                system_text = str(msg.content)
                break

        if "[ROLE: PLANNER]" in system_text:
            return self._mock_planner(messages)
        if "[ROLE: RESEARCHER]" in system_text:
            return self._mock_researcher(messages)
        if "[ROLE: RESPONDER]" in system_text:
            return self._mock_responder(messages)

        return AIMessage(content="DemoResearchLLM response.")

    def _mock_planner(self, messages: list[BaseMessage]) -> AIMessage:
        last_human = ""
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                last_human = str(msg.content).strip()
                break

        lower = last_human.lower()
        has_findings = "existing findings count: 0" not in " ".join(
            str(m.content).lower() for m in messages if isinstance(m, SystemMessage)
        )

        # Follow-up questions that ask to summarize/list sources reuse prior state.
        reuse_keywords = ("summarize", "sources", "what did we find", "recap", "citations")
        needs_research = not (has_findings and any(k in lower for k in reuse_keywords))

        plan = (
            [
                f"Search local knowledge base for '{last_human}'",
                f"Run web search for broader context on '{last_human}'",
                "Synthesize findings with inline source citations",
            ]
            if needs_research
            else ["Review collected findings and sources from memory", "Answer follow-up directly"]
        )

        payload = {
            "research_topic": last_human,
            "needs_research": needs_research,
            "research_plan": plan,
        }
        return AIMessage(content=json.dumps(payload))

    def _mock_researcher(self, messages: list[BaseMessage]) -> AIMessage:
        # Find the most recent human message and count tool messages since then.
        last_human_idx = -1
        last_human_text = ""
        for idx, msg in enumerate(messages):
            if isinstance(msg, HumanMessage):
                last_human_idx = idx
                last_human_text = str(msg.content).strip()

        turn_tools = [
            msg for msg in messages[last_human_idx + 1 :] if isinstance(msg, ToolMessage)
        ]
        called_names = [getattr(msg, "name", "") for msg in turn_tools]

        # Step 1: Call document_retrieval first (unless user explicitly tests web error).
        if "simulate_error" in last_human_text.lower() and "web_search" not in called_names:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "web_search",
                        "args": {"query": last_human_text},
                        "id": "demo_call_err_1",
                    }
                ],
            )

        if "document_retrieval" not in called_names:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "document_retrieval",
                        "args": {"query": last_human_text},
                        "id": "demo_call_doc_1",
                    }
                ],
            )

        # Step 2: Follow up with web_search to demonstrate multi-step tool calling.
        if "web_search" not in called_names:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "web_search",
                        "args": {"query": last_human_text},
                        "id": "demo_call_web_2",
                    }
                ],
            )

        # Step 3: All tools done -> return plain AI message so graph moves to Responder.
        return AIMessage(
            content=(
                f"Completed multi-step research on '{last_human_text}' using both "
                "local document retrieval and simulated web search."
            )
        )

    def _mock_responder(self, messages: list[BaseMessage]) -> AIMessage:
        system_text = ""
        for msg in messages:
            if isinstance(msg, SystemMessage):
                system_text = str(msg.content)
                break

        # Extract JSON blocks injected into the responder SystemMessage.
        findings_match = re.search(
            r"COLLECTED_FINDINGS:\n(\[.*?\])\n\nCOLLECTED_SOURCES:",
            system_text,
            flags=re.DOTALL,
        )
        sources_match = re.search(
            r"COLLECTED_SOURCES:\n(\[.*?\])\n\nLATEST_USER_QUESTION:",
            system_text,
            flags=re.DOTALL,
        )
        question_match = re.search(
            r"LATEST_USER_QUESTION:\n(.*)",
            system_text,
            flags=re.DOTALL,
        )

        findings = json.loads(findings_match.group(1)) if findings_match else []
        sources = json.loads(sources_match.group(1)) if sources_match else []
        question = question_match.group(1).strip() if question_match else "your question"

        if not findings:
            return AIMessage(
                content=(
                    f"Ooh, interesting question—I dug through both our local notes and "
                    f"sample articles for **\"{question}\"**, but came up empty-handed!\n\n"
                    "Try asking me about **LangGraph**, **RAG patterns**, **AI agent evaluation**, "
                    "or **renewable grid battery storage** (or run live mode to search the web!)."
                )
            )

        # Rank findings so the most relevant ones for the latest question appear first,
        # while keeping all collected sources available for follow-up recaps.
        q_tokens = {w for w in re.findall(r"[a-z0-9]+", question.lower()) if len(w) > 1}
        ranked = sorted(
            findings,
            key=lambda f: len(
                q_tokens & set(re.findall(r"[a-z0-9]+", f"{f['title']} {f['snippet']}".lower()))
            ),
            reverse=True,
        )
        top_findings = ranked[:5]
        cited_ids = {item["source_id"] for item in top_findings}
        relevant_sources = [s for s in sources if s["source_id"] in cited_ids] or sources

        bullets = [
            f"- **{item['title']}** [{item['source_id']}]: {item['snippet']}"
            for item in top_findings
        ]
        source_lines = [
            f"- `[{s['source_id']}]` **{s['title']}** ({s['tool']}: `{s['location']}`)"
            for s in relevant_sources
        ]

        answer = (
            f"### Hey! Here's what I uncovered about: {question}\n\n"
            "I love digging into this—here are the standout pieces from what we found:\n\n"
            + "\n".join(bullets)
            + "\n\nWant to zoom in on any of these or compare another angle?\n\n### Sources\n"
            + "\n".join(source_lines)
        )
        return AIMessage(content=answer)


def get_llm(use_demo: bool = False, model_name: Optional[str] = None) -> Any:
    """
    Create the chat model used across graph nodes.

    Args:
        use_demo: If True, returns `DemoResearchLLM` (no API key required).
        model_name: Optional Gemini model override (defaults to `GEMINI_MODEL` env var
            or `gemini-3.5-flash-lite`).
    """
    if use_demo:
        return DemoResearchLLM()

    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise MissingAPIKeyError(
            "GOOGLE_API_KEY is missing or still set to the placeholder in `.env`. "
            "Get a free key at https://aistudio.google.com/app/apikey or run with `--demo`."
        )

    from langchain_google_genai import ChatGoogleGenerativeAI

    selected_model = model_name or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    return ChatGoogleGenerativeAI(
        model=selected_model,
        google_api_key=api_key,
    )

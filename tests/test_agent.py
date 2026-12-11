"""
Automated tests for the LangGraph Research Agent.

Covers:
1. Both tools (`web_search` and `document_retrieval`) returning structured results.
2. Multi-step graph execution (planner -> researcher -> tools -> researcher -> responder).
3. Multi-turn state persistence via MemorySaver (`thread_id`) and follow-up reuse.
4. Graceful error handling for both empty user input and simulated tool failures,
   including verifying the same conversation thread still works afterward.
"""

import json
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.graph import _extract_text, _messages_for_researcher, build_research_graph, run_turn
from src.tools import document_retrieval, set_web_search_mode, web_search


def test_extract_text_handles_string_and_multiblock_content():
    assert _extract_text("plain reply") == "plain reply"
    blocks = [
        {"type": "thinking", "thinking": "internal"},
        {"type": "text", "text": "Hello "},
        {"type": "text", "text": "world!"},
    ]
    assert _extract_text(blocks) == "Hello world!"


def test_messages_for_researcher_strips_empty_and_old_tool_turns():
    history = [
        HumanMessage(content="turn 1 question"),
        AIMessage(content="", tool_calls=[{"name": "web_search", "args": {"query": "q1"}, "id": "c1"}]),
        ToolMessage(content="{}", tool_call_id="c1", name="web_search"),
        AIMessage(content="", tool_calls=[{"name": "web_search", "args": {"query": "q2"}, "id": "c2"}]),
        ToolMessage(content="{}", tool_call_id="c2", name="web_search"),
        AIMessage(content="turn 1 final answer"),
        HumanMessage(content="   "),
        AIMessage(content="### Handled Error Gracefully"),
        HumanMessage(content="turn 3 question"),
    ]
    cleaned = _messages_for_researcher(history)
    assert [type(m).__name__ for m in cleaned] == ["HumanMessage", "AIMessage", "HumanMessage"]
    assert [m.content for m in cleaned] == [
        "turn 1 question",
        "turn 1 final answer",
        "turn 3 question",
    ]


def test_document_retrieval_returns_structured_sources():
    raw = document_retrieval.invoke({"query": "LangGraph MemorySaver state"})
    data = json.loads(raw)
    assert data["tool"] == "document_retrieval"
    assert data["result_count"] >= 1
    first = data["results"][0]
    assert first["source_id"].startswith("doc-")
    assert "data/docs/" in first["location"]


def test_web_search_returns_structured_sources():
    set_web_search_mode("simulated")
    raw = web_search.invoke({"query": "LangGraph conditional routing"})
    data = json.loads(raw)
    assert data["tool"] == "web_search"
    assert data["mode"] == "simulated"
    assert data["result_count"] >= 1
    first = data["results"][0]
    assert first["source_id"].startswith("web-")
    assert first["location"].startswith("https://")


def test_live_duckduckgo_web_search_normalization(monkeypatch):
    class FakeDDGS:
        def text(self, query, max_results=3):
            return [
                {
                    "title": "LangGraph Official Docs",
                    "href": "/go/v1/opaque-redirect",
                    "body": "Build stateful, multi-actor applications with LLMs.",
                }
            ]

    import ddgs

    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    set_web_search_mode("live")
    raw = web_search.invoke({"query": "LangGraph stateful agents"})
    data = json.loads(raw)
    assert data["mode"] == "live"
    assert data["result_count"] == 1
    assert data["results"][0]["source_id"].startswith("web-")
    assert data["results"][0]["location"] == "https://duckduckgo.com/?q=LangGraph+Official+Docs"


def test_live_duckduckgo_empty_results_handled_cleanly(monkeypatch):
    import ddgs
    from ddgs.exceptions import DDGSException

    class EmptyDDGS:
        def text(self, query, max_results=3):
            raise DDGSException("No results found.")

    monkeypatch.setattr(ddgs, "DDGS", EmptyDDGS)
    set_web_search_mode("live")
    raw = web_search.invoke({"query": "veryobscurequeryxyz123"})
    data = json.loads(raw)
    assert data["mode"] == "live"
    assert data["result_count"] == 0
    assert data["results"] == []


def test_multi_step_research_and_multi_turn_state_persistence():
    graph = build_research_graph(use_demo=True)
    thread_id = "test-persistence-thread"

    # Turn 1: New research topic -> should call both document_retrieval and web_search.
    state_1 = run_turn(
        graph,
        "How does LangGraph handle state and RAG citations?",
        thread_id=thread_id,
    )
    assert state_1["needs_research"] is True
    assert state_1["tool_iterations"] == 2
    assert len(state_1["findings"]) >= 2
    assert len(state_1["sources"]) >= 2

    tool_names = {
        msg.name for msg in state_1["messages"] if isinstance(msg, ToolMessage)
    }
    assert {"document_retrieval", "web_search"}.issubset(tool_names)

    final_reply_1 = str(state_1["messages"][-1].content)
    assert "Sources" in final_reply_1

    prior_source_count = len(state_1["sources"])

    # Turn 2: Follow-up asking to summarize existing sources -> skips tools, keeps state.
    state_2 = run_turn(
        graph,
        "Please summarize the sources we found.",
        thread_id=thread_id,
    )
    assert state_2["needs_research"] is False
    assert state_2["tool_iterations"] == 0
    assert len(state_2["sources"]) == prior_source_count
    assert "Sources" in str(state_2["messages"][-1].content)


def test_graceful_error_handling_for_empty_input_and_tool_failure():
    graph = build_research_graph(use_demo=True)
    thread_id = "test-error-thread"

    # Case A: Empty query -> handled by error_handler without crashing.
    empty_state = run_turn(graph, "   ", thread_id=thread_id)
    assert "Handled Error Gracefully" in str(empty_state["messages"][-1].content)
    assert empty_state["error"] is None

    # Case B: Valid turn first so we verify findings survive a later tool error.
    ok_state = run_turn(graph, "renewable grid battery storage", thread_id=thread_id)
    assert len(ok_state["sources"]) >= 1
    saved_sources_count = len(ok_state["sources"])

    # Case C: Simulated tool outage -> handled gracefully, prior sources preserved.
    err_state = run_turn(
        graph,
        "simulate_error check grid storage",
        thread_id=thread_id,
    )
    err_reply = str(err_state["messages"][-1].content)
    assert "Handled Error Gracefully" in err_reply
    assert "Simulated web search outage" in err_reply
    assert len(err_state["sources"]) == saved_sources_count

    # Case D: Thread remains healthy on the next turn after an error!
    recovery_state = run_turn(
        graph,
        "Summarize the sources we still have.",
        thread_id=thread_id,
    )
    assert "Sources" in str(recovery_state["messages"][-1].content)


def test_web_ui_endpoints_multi_turn_and_trace():
    from fastapi.testclient import TestClient
    from app import create_app

    client = TestClient(create_app(use_demo=True))

    home = client.get("/")
    assert home.status_code == 200
    assert "Scout" in home.text

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    thread_id = client.post("/api/new").json()["thread_id"]

    # Turn 1: research query traces through planner -> researcher -> tools -> responder
    turn1 = client.post(
        "/api/chat",
        json={"message": "How does LangGraph handle state?", "thread_id": thread_id},
    )
    assert turn1.status_code == 200
    d1 = turn1.json()
    assert "planner" in d1["visited_nodes"]
    assert "tools" in d1["visited_nodes"]
    assert "responder" in d1["visited_nodes"]
    assert len(d1["state"]["sources"]) >= 2

    # Turn 2: follow-up reuses memory
    turn2 = client.post(
        "/api/chat",
        json={"message": "Summarize the sources we collected.", "thread_id": thread_id},
    )
    assert turn2.status_code == 200
    d2 = turn2.json()
    assert d2["visited_nodes"] == ["planner", "responder"]
    assert d2["state"]["findings_count"] == d1["state"]["findings_count"]

    # State inspection endpoint matches
    st = client.get(f"/api/state?thread_id={thread_id}").json()
    assert st["findings_count"] == d1["state"]["findings_count"]

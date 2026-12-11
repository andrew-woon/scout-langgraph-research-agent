"""
Browser Web Chat UI server for Scout — the LangGraph Research Buddy.

Usage:
    python app.py                  # Live Google Gemini + DuckDuckGo Web UI
    python app.py --demo           # Offline Demo mode (no API key needed)
    python app.py --offline-search # Live Gemini + simulated web index
"""

import argparse
import os
import threading
import uuid
import webbrowser
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from langchain_core.messages import HumanMessage, ToolMessage
from pydantic import BaseModel

from src.graph import _extract_text, build_research_graph, run_turn_with_trace
from src.llm import MissingAPIKeyError
from src.tools import get_web_search_mode

PROJECT_ROOT = Path(__file__).resolve().parent
WEB_INDEX = PROJECT_ROOT / "web" / "index.html"
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")


class ChatRequest(BaseModel):
    message: str
    thread_id: Optional[str] = None


class NewThreadResponse(BaseModel):
    thread_id: str


def _serialize_state(state: dict[str, Any], thread_id: str) -> dict[str, Any]:
    """Extract UI-friendly state fields from LangGraph's AgentState."""
    messages = state.get("messages", [])
    last_human_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], HumanMessage):
            last_human_idx = idx
            break

    turn_tools = [
        getattr(m, "name", "")
        for m in messages[last_human_idx + 1 :]
        if isinstance(m, ToolMessage) and getattr(m, "name", "")
    ]

    return {
        "thread_id": thread_id,
        "research_topic": state.get("research_topic", ""),
        "research_plan": state.get("research_plan", []),
        "needs_research": state.get("needs_research", True),
        "tool_iterations": state.get("tool_iterations", 0),
        "tools_used_this_turn": list(dict.fromkeys(turn_tools)),
        "findings_count": len(state.get("findings", [])),
        "sources": state.get("sources", []),
    }


def create_app(use_demo: bool = False, offline_search: bool = False) -> FastAPI:
    """Create the FastAPI application wrapping the compiled LangGraph agent."""
    use_offline_search = offline_search or use_demo
    graph = build_research_graph(use_demo=use_demo, offline_search=use_offline_search)
    lock = threading.Lock()

    web_app = FastAPI(title="Scout — LangGraph Research Buddy")
    web_app.state.use_demo = use_demo

    @web_app.get("/", response_class=HTMLResponse)
    def serve_ui() -> HTMLResponse:
        if not WEB_INDEX.exists():
            raise HTTPException(status_code=404, detail="web/index.html not found.")
        return HTMLResponse(WEB_INDEX.read_text(encoding="utf-8"))

    @web_app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "llm_mode": "Offline Demo (DemoResearchLLM)" if use_demo else "Live Google Gemini",
            "search_mode": "Simulated Offline Index"
            if get_web_search_mode() == "simulated"
            else "Live DuckDuckGo + Local Docs",
        }

    @web_app.post("/api/new", response_model=NewThreadResponse)
    def new_thread() -> NewThreadResponse:
        return NewThreadResponse(thread_id=f"web-{uuid.uuid4().hex[:8]}")

    @web_app.get("/api/state")
    def get_thread_state(thread_id: str) -> dict[str, Any]:
        config = {"configurable": {"thread_id": thread_id}}
        with lock:
            snapshot = graph.get_state(config)
        values = dict(snapshot.values) if snapshot and snapshot.values else {}
        return _serialize_state(values, thread_id=thread_id)

    @web_app.post("/api/chat")
    def chat(req: ChatRequest) -> dict[str, Any]:
        thread_id = (req.thread_id or "").strip() or f"web-{uuid.uuid4().hex[:8]}"
        with lock:
            result = run_turn_with_trace(graph, req.message, thread_id=thread_id)

        state = result["state"]
        visited_nodes = result["visited_nodes"]
        messages = state.get("messages", [])
        reply = _extract_text(messages[-1].content) if messages else ""

        return {
            "reply": reply,
            "visited_nodes": visited_nodes,
            "state": _serialize_state(state, thread_id=thread_id),
        }

    return web_app


def main() -> int:
    parser = argparse.ArgumentParser(description="Scout — LangGraph Research Buddy Web UI")
    parser.add_argument("--demo", action="store_true", help="Run with offline DemoResearchLLM.")
    parser.add_argument(
        "--offline-search",
        action="store_true",
        help="Use simulated web index instead of live DuckDuckGo.",
    )
    parser.add_argument("--port", type=int, default=8000, help="Local port (default: 8000).")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser.")
    args = parser.parse_args()

    use_demo = args.demo
    if not use_demo:
        api_key = os.getenv("GOOGLE_API_KEY", "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            print("Note: GOOGLE_API_KEY not found in .env; launching Web UI in --demo mode.")
            use_demo = True

    try:
        fastapi_app = create_app(use_demo=use_demo, offline_search=args.offline_search)
    except MissingAPIKeyError as exc:
        print(f"Configuration error: {exc}")
        return 1

    url = f"http://127.0.0.1:{args.port}"
    print(f"\nScout Web UI is running at {url}")
    print("Press Ctrl+C in this window to stop the server.\n")

    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    import uvicorn

    uvicorn.run(fastapi_app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

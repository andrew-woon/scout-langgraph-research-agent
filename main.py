"""
CLI entry point and scripted multi-turn demo for the LangGraph Research Agent.

Usage:
    python main.py                  # Interactive chat using Google Gemini (.env)
    python main.py --demo           # Interactive chat using offline DemoResearchLLM
    python main.py --scripted-demo  # Automated 3-turn demo (live Gemini if key set, else Demo)
"""

import argparse
import os
import sys
import uuid
from pathlib import Path
from dotenv import load_dotenv

from src.graph import build_research_graph, run_turn
from src.llm import MissingAPIKeyError

PROJECT_ROOT = Path(__file__).resolve().parent


def _print_turn_diagnostics(state: dict, turn_num: int) -> None:
    """Display state persistence and tool-usage details after each turn."""
    plan = state.get("research_plan", [])
    sources = state.get("sources", [])
    findings = state.get("findings", [])
    needs_research = state.get("needs_research", True)
    iterations = state.get("tool_iterations", 0)

    print(f"\n[Turn {turn_num} State Snapshot]")
    print(f"  Topic           : {state.get('research_topic', '')}")
    print(f"  Needs research  : {needs_research}")
    print(f"  Tool iterations : {iterations}")
    print(f"  Plan            : {' -> '.join(plan)}")
    print(f"  Total findings  : {len(findings)} | Total unique sources: {len(sources)}")


def _print_assistant_reply(state: dict) -> None:
    messages = state.get("messages", [])
    if not messages:
        return
    print("\nAssistant:\n")
    print(messages[-1].content)
    print("-" * 70)


def run_scripted_demo(use_demo: bool, offline_search: bool) -> None:
    """Run a 3-turn scripted demo showing multi-step tools, state persistence, and error recovery."""
    mode_label = "Offline Demo Mode (DemoResearchLLM)" if use_demo else "Live Google Gemini Mode"
    search_label = "Simulated Web Search" if (use_demo or offline_search) else "Live DuckDuckGo Search"
    print(f"=== LangGraph Research Agent — Scripted Demo ({mode_label} | {search_label}) ===")
    graph = build_research_graph(use_demo=use_demo, offline_search=offline_search or use_demo)
    thread_id = "scripted-demo-thread"

    demo_turns = [
        "How does LangGraph manage state and conditional routing in research agents?",
        "Summarize the sources we collected so far.",
        "simulate_error check renewable grid battery trends",
    ]

    for idx, prompt in enumerate(demo_turns, start=1):
        print(f"\n>>> Turn {idx} User: {prompt}")
        state = run_turn(graph, prompt, thread_id=thread_id)
        _print_turn_diagnostics(state, turn_num=idx)
        _print_assistant_reply(state)


def run_interactive(use_demo: bool, offline_search: bool) -> None:
    """Run an interactive multi-turn CLI session with thread-based state persistence."""
    use_offline_search = offline_search or use_demo
    graph = build_research_graph(use_demo=use_demo, offline_search=use_offline_search)
    thread_id = f"session-{uuid.uuid4().hex[:8]}"
    turn = 0

    mode_label = "Offline Demo Mode" if use_demo else "Live Google Gemini Mode"
    search_label = "Simulated Web Index" if use_offline_search else "Live DuckDuckGo + Local Docs"
    print("=" * 70)
    print(f"LangGraph Research Agent ({mode_label} | {search_label})")
    print(f"Session thread_id: {thread_id}")
    print("Commands: '/state' inspect memory | '/new' new thread | 'exit' quit")
    print("Tip: Include 'simulate_error' in a query to test graceful error recovery.")
    print("=" * 70)

    while True:
        try:
            user_input = input("\nYou: ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        cleaned = user_input.strip()
        if cleaned.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if cleaned == "/new":
            thread_id = f"session-{uuid.uuid4().hex[:8]}"
            turn = 0
            print(f"Started a fresh conversation thread: {thread_id}")
            continue

        if cleaned == "/state":
            snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
            values = snapshot.values if snapshot else {}
            print("\n[Persisted Thread State]")
            print(f"  thread_id      : {thread_id}")
            print(f"  research_topic : {values.get('research_topic', 'None')}")
            print(f"  findings count : {len(values.get('findings', []))}")
            print(f"  sources count  : {len(values.get('sources', []))}")
            for src in values.get("sources", []):
                print(f"    - [{src['source_id']}] {src['title']} ({src['location']})")
            continue

        turn += 1
        state = run_turn(graph, user_input, thread_id=thread_id)
        _print_turn_diagnostics(state, turn_num=turn)
        _print_assistant_reply(state)


def main() -> int:
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="LangGraph Stateful Research Agent")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run with offline DemoResearchLLM instead of calling Google Gemini.",
    )
    parser.add_argument(
        "--offline-search",
        action="store_true",
        help="Use simulated web articles instead of live DuckDuckGo queries.",
    )
    parser.add_argument(
        "--scripted-demo",
        action="store_true",
        help="Run an automated 3-turn walkthrough for evaluation or video recording.",
    )
    args = parser.parse_args()

    use_demo = args.demo
    if args.scripted_demo and not use_demo:
        api_key = os.getenv("GOOGLE_API_KEY", "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            print(
                "Note: GOOGLE_API_KEY not found in .env; running --scripted-demo in --demo mode.\n"
            )
            use_demo = True

    try:
        if args.scripted_demo:
            run_scripted_demo(use_demo=use_demo, offline_search=args.offline_search)
        else:
            run_interactive(use_demo=use_demo, offline_search=args.offline_search)
    except MissingAPIKeyError as exc:
        print(f"\nConfiguration error: {exc}", file=sys.stderr)
        print("Quick test without an API key: python main.py --demo", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

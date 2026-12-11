"""
Research tools for the LangGraph agent.

Includes two LangChain tools:
1. `web_search` — live online search via DuckDuckGo (`ddgs`) by default, with an
   offline simulated search mode (`WEB_SEARCH_MODE=simulated` or `--demo`) and a
   `simulate_error` trigger for testing error recovery.
2. `document_retrieval` — local knowledge base search across `data/docs/*.md`.

Both tools return JSON strings containing structured `results` so that:
- The LLM can read the snippets and cite exact `source_id` values.
- The graph's tool-execution node can extract `findings` and `sources` into `AgentState`.
"""

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote_plus
from langchain_core.tools import tool

_WEB_SEARCH_MODE: str = os.getenv("WEB_SEARCH_MODE", "live").strip().lower()


def set_web_search_mode(mode: Literal["live", "simulated"]) -> None:
    """Switch `web_search` between live DuckDuckGo queries and the offline index."""
    global _WEB_SEARCH_MODE
    _WEB_SEARCH_MODE = mode


def get_web_search_mode() -> str:
    """Return the active web search mode ('live' or 'simulated')."""
    return _WEB_SEARCH_MODE

# Locate `data/docs` relative to the project root (one level above `src/`).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "data" / "docs"

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "to",
    "what", "when", "where", "which", "who", "why", "with", "vs",
}

# Curated simulated web search index for offline, deterministic, zero-key demos.
SIMULATED_WEB_INDEX: list[dict[str, str]] = [
    {
        "source_id": "web-1",
        "title": "Building Stateful Multi-Step Agents with LangGraph (2026 Guide)",
        "url": "https://example.com/blog/langgraph-stateful-agents",
        "content": (
            "LangGraph models agent workflows as stateful graphs with nodes, conditional "
            "edges, and cyclic loops. Unlike single-pass chains, a planner node can "
            "decompose a topic, a researcher node can iterate with tools, and a responder "
            "node can synthesize cited answers using persistent MemorySaver checkpoints."
        ),
        "tags": "langgraph agent state workflow nodes edges memorysaver multi-turn",
    },
    {
        "source_id": "web-2",
        "title": "LangChain vs. LangGraph: Choosing the Right Abstraction",
        "url": "https://example.com/docs/langchain-vs-langgraph",
        "content": (
            "Standard LangChain LCEL chains excel at linear pipelines, whereas LangGraph "
            "is designed for cyclical agentic reasoning, explicit state schemas, human-in-the-loop "
            "pauses, and fine-grained error recovery paths via conditional routing."
        ),
        "tags": "langchain langgraph comparison workflow conditional routing state",
    },
    {
        "source_id": "web-3",
        "title": "Agentic RAG in Production: Combining Web and Local Knowledge",
        "url": "https://example.com/articles/agentic-rag-production",
        "content": (
            "Combining local document retrieval with web search lets an AI researcher "
            "verify internal policies against external updates. Tracking source IDs across "
            "conversation turns prevents citation drift when users ask follow-up questions."
        ),
        "tags": "rag retrieval search hybrid citations agentic production",
    },
    {
        "source_id": "web-4",
        "title": "Graceful Error Handling Patterns for LLM Tool Calls",
        "url": "https://example.com/engineering/llm-tool-error-handling",
        "content": (
            "Production agents should wrap tool execution in exception handlers, record "
            "structured errors in graph state, and route to a dedicated fallback or recovery "
            "node rather than crashing the conversation thread."
        ),
        "tags": "error handling fallback tool exception recovery langgraph",
    },
    {
        "source_id": "web-5",
        "title": "Global Grid Battery Storage Trends in 2026",
        "url": "https://example.com/energy/grid-battery-trends-2026",
        "content": (
            "Utility-scale LFP battery deployments grew rapidly in 2025-2026 as costs fell "
            "below $115/kWh at the pack level. Grid operators increasingly pair 4-hour LFP "
            "systems with long-duration storage pilots like iron-air and vanadium flow batteries."
        ),
        "tags": "renewable energy battery storage lfp grid solar wind ldes",
    },
    {
        "source_id": "web-6",
        "title": "Evaluating AI Agents: Benchmarks Beyond Accuracy",
        "url": "https://example.com/research/evaluating-ai-agents",
        "content": (
            "Effective agent evaluation measures tool-call precision, multi-turn state "
            "retention, latency, token efficiency, and citation faithfulness alongside final "
            "answer quality."
        ),
        "tags": "evaluation benchmark testing agent metrics accuracy citations",
    },
]


def _tokenize(text: str) -> set[str]:
    """Extract lowercase alphanumeric keywords excluding common stop words."""
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    return {t for t in tokens if len(t) > 1 and t not in STOP_WORDS}


def _score_match(query_tokens: set[str], text: str) -> int:
    """Count keyword overlap between query tokens and candidate text."""
    if not query_tokens:
        return 0
    return len(query_tokens & _tokenize(text))


def _live_duckduckgo_search(query: str, max_results: int = 3) -> list[dict[str, Any]]:
    """Query DuckDuckGo via `ddgs` and normalize results into our standard schema."""
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException

    try:
        raw_results = list(DDGS().text(query, max_results=max_results))
    except DDGSException as exc:
        # `ddgs` v9 raises DDGSException("No results found.") on empty matches;
        # treat empty matches as 0 results rather than a network outage.
        if "no results" in str(exc).lower():
            return []
        raise

    normalized: list[dict[str, Any]] = []
    for item in raw_results:
        url = str(item.get("href") or item.get("link") or "").strip()
        title = str(item.get("title") or "Untitled Web Result").strip()
        snippet = str(item.get("body") or item.get("snippet") or "").strip()
        if not url and not snippet:
            continue
        # Some ddgs backends return opaque `/go/v1/...` redirect paths; normalize to a clean link.
        if url.startswith("/"):
            url = f"https://duckduckgo.com/?q={quote_plus(title)}"
        # Stable short ID derived from URL/title so citations stay consistent across turns.
        short_hash = hashlib.sha1((url or title).encode("utf-8")).hexdigest()[:6]
        normalized.append(
            {
                "source_id": f"web-{short_hash}",
                "title": title,
                "location": url or "https://duckduckgo.com",
                "snippet": snippet[:450],
                "tool": "web_search",
                "relevance_score": 1,
            }
        )
    return normalized


def _simulated_web_search(query: str, max_results: int = 3) -> list[dict[str, Any]]:
    """Search the curated offline article list when running in simulated mode."""
    query_tokens = _tokenize(query)
    scored: list[tuple[int, dict[str, str]]] = []
    for item in SIMULATED_WEB_INDEX:
        searchable = f"{item['title']} {item['content']} {item['tags']}"
        score = _score_match(query_tokens, searchable)
        if score > 0:
            scored.append((score, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [
        {
            "source_id": item["source_id"],
            "title": item["title"],
            "location": item["url"],
            "snippet": item["content"],
            "tool": "web_search",
            "relevance_score": score,
        }
        for score, item in scored[:max_results]
    ]


@tool
def web_search(query: str) -> str:
    """
    Search the web for up-to-date online articles and URLs on a research query.

    Uses live DuckDuckGo search by default (or the offline simulated index when
    running with `--demo` / `--offline-search`).

    Args:
        query: A concise search query string. Include 'simulate_error' to test
            graceful error handling.
    """
    cleaned = (query or "").strip()
    if not cleaned:
        raise ValueError("web_search query cannot be empty.")

    # Deliberate trigger so demos and tests can verify graceful error handling.
    if "simulate_error" in cleaned.lower() or "network_error" in cleaned.lower():
        raise ConnectionError(
            "Simulated web search outage: search service timed out (HTTP 503)."
        )

    mode = get_web_search_mode()
    if mode == "simulated":
        top_matches = _simulated_web_search(cleaned, max_results=3)
    else:
        try:
            top_matches = _live_duckduckgo_search(cleaned, max_results=3)
        except Exception as exc:
            raise ConnectionError(f"Live DuckDuckGo search failed: {exc}") from exc

    return json.dumps(
        {
            "tool": "web_search",
            "mode": mode,
            "query": cleaned,
            "result_count": len(top_matches),
            "results": top_matches,
        },
        indent=2,
    )


@tool
def document_retrieval(query: str) -> str:
    """
    Retrieve relevant excerpts from the local markdown knowledge base (`data/docs/`).

    Args:
        query: Keywords or question to search inside local research documents.
    """
    cleaned = (query or "").strip()
    if not cleaned:
        raise ValueError("document_retrieval query cannot be empty.")

    if "simulate_doc_error" in cleaned.lower():
        raise RuntimeError("Simulated document store read failure.")

    if not DOCS_DIR.exists():
        raise FileNotFoundError(f"Local knowledge base folder not found: {DOCS_DIR}")

    query_tokens = _tokenize(cleaned)
    candidates: list[tuple[int, dict[str, Any]]] = []

    for idx, doc_path in enumerate(sorted(DOCS_DIR.glob("*.md")), start=1):
        text = doc_path.read_text(encoding="utf-8")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        title = lines[0].lstrip("# ").strip() if lines else doc_path.stem

        # Split document into sections by markdown headings for focused snippets.
        sections = re.split(r"\n(?=#{1,3}\s)", text.strip())
        for sec_idx, section in enumerate(sections, start=1):
            score = _score_match(query_tokens, f"{title} {section}")
            if score > 0:
                snippet = re.sub(r"\s+", " ", section).strip()[:450]
                candidates.append(
                    (
                        score,
                        {
                            "source_id": f"doc-{idx}.{sec_idx}",
                            "title": title,
                            "location": f"data/docs/{doc_path.name}",
                            "snippet": snippet,
                            "tool": "document_retrieval",
                            "relevance_score": score,
                        },
                    )
                )

    candidates.sort(key=lambda pair: pair[0], reverse=True)
    top_matches = [item for _, item in candidates[:3]]

    return json.dumps(
        {
            "tool": "document_retrieval",
            "query": cleaned,
            "result_count": len(top_matches),
            "results": top_matches,
        },
        indent=2,
    )


TOOLS = [web_search, document_retrieval]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

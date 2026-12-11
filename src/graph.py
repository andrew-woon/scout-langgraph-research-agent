"""
LangGraph workflow definition for the stateful Research Agent.

Graph architecture (5 nodes + conditional routing + MemorySaver persistence):

    START -> planner
      |-- (empty/invalid input) -------------> error_handler -> END
      |-- (needs_research == False) ---------> responder -----> END
      '-- (needs_research == True) ----------> researcher
                                                  |-- (error) ----------> error_handler -> END
                                                  |-- (has tool_calls) -> tools
                                                  |                         |-- (error) -> error_handler -> END
                                                  |                         '-- (ok) ----> researcher (loop)
                                                  '-- (done / max iter) -> responder -> END
"""

import hashlib
import json
import re
from typing import Any, Literal, Optional
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.llm import get_llm
from src.state import AgentState
from src.tools import TOOLS, TOOLS_BY_NAME, set_web_search_mode

MAX_TOOL_ITERATIONS = 4


def _extract_text(content: Any) -> str:
    """Normalize string or Gemini 3.x list-of-blocks message content to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content or "")


def _strip_json_fences(raw: str) -> str:
    """Remove optional ```json ... ``` markdown fences around LLM JSON output."""
    text = raw.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text


def _get_latest_human_text(messages: list[BaseMessage]) -> str:
    """Return the content of the most recent HumanMessage, or empty string."""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return _extract_text(msg.content).strip()
    return ""


def _conversation_dialogue_only(messages: list[BaseMessage]) -> list[BaseMessage]:
    """
    Keep clean, non-empty Human/AI dialogue turns without orphaned messages.

    Filters out raw tool messages, empty HumanMessages (which Gemini rejects),
    and any AI reply whose preceding HumanMessage was empty.
    """
    dialogue: list[BaseMessage] = []
    skip_next_ai = False
    for msg in messages:
        if isinstance(msg, HumanMessage):
            text = _extract_text(msg.content).strip()
            if text:
                dialogue.append(HumanMessage(content=text))
                skip_next_ai = False
            else:
                skip_next_ai = True
        elif isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
            text = _extract_text(msg.content).strip()
            if text and not skip_next_ai:
                dialogue.append(AIMessage(content=text))
            skip_next_ai = False
    return dialogue


def _messages_for_researcher(messages: list[BaseMessage]) -> list[BaseMessage]:
    """
    Build a Gemini-valid message list for the researcher node.

    Slicing `messages[-N:]` arbitrarily can cut into an older turn's
    `(AIMessage(tool_calls), ToolMessage)` sequence and trigger a Gemini 400 error.
    Instead, include up to 4 prior clean dialogue messages followed by ALL
    messages from the current non-empty user turn onward.
    """
    last_human_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if isinstance(msg, HumanMessage) and _extract_text(msg.content).strip():
            last_human_idx = idx
            break

    if last_human_idx == -1:
        return _conversation_dialogue_only(messages)[-4:]

    prior_dialogue = _conversation_dialogue_only(messages[:last_human_idx])[-4:]
    current_turn = messages[last_human_idx:]
    return [*prior_dialogue, *current_turn]


def build_research_graph(
    use_demo: bool = False,
    model_name: Optional[str] = None,
    checkpointer: Optional[Any] = None,
    offline_search: Optional[bool] = None,
) -> Any:
    """
    Build and compile the LangGraph research agent.

    Args:
        use_demo: Use the offline deterministic DemoResearchLLM instead of Gemini.
        model_name: Optional Gemini model name override.
        checkpointer: Optional LangGraph checkpointer (defaults to `MemorySaver()`).
        offline_search: Force simulated web search instead of live DuckDuckGo
            (defaults to True when `use_demo=True`, False otherwise).
    """
    use_simulated = use_demo if offline_search is None else offline_search
    set_web_search_mode("simulated" if use_simulated else "live")

    llm = get_llm(use_demo=use_demo, model_name=model_name)
    researcher_llm = llm.bind_tools(TOOLS)

    # ------------------------------------------------------------------
    # Node 1: PLANNER
    # Validates input, resets per-turn counters, and decides whether the
    # agent needs to run new tool searches or can reuse existing findings.
    # ------------------------------------------------------------------
    def planner_node(state: AgentState) -> dict[str, Any]:
        user_query = _get_latest_human_text(state.get("messages", []))
        if not user_query:
            return {
                "error": "Empty research topic provided. Please enter a question or topic.",
                "needs_research": False,
                "tool_iterations": 0,
            }

        prior_topic = state.get("research_topic", "")
        existing_findings = state.get("findings", [])
        existing_sources = state.get("sources", [])

        planner_prompt = SystemMessage(
            content=(
                "[ROLE: PLANNER]\n"
                "You are the Planner node in a research agent.\n"
                f"Previous research topic: {prior_topic or 'None'}\n"
                f"Existing findings count: {len(existing_findings)}\n"
                f"Existing sources count: {len(existing_sources)}\n\n"
                "Analyze the latest user request and decide:\n"
                "1. `research_topic`: a concise topic label (reuse or refine the previous topic if this is a follow-up).\n"
                "2. `needs_research`: `true` if new tool searches are needed; `false` ONLY if existing findings "
                "already contain everything needed (e.g., user asks to summarize or list sources already found).\n"
                "3. `research_plan`: list of 2-3 short action steps.\n\n"
                "Respond ONLY with valid JSON matching:\n"
                '{"research_topic": "...", "needs_research": true, "research_plan": ["...", "..."]}'
            )
        )

        dialogue = _conversation_dialogue_only(state.get("messages", []))
        try:
            response = llm.invoke([planner_prompt, *dialogue[-6:]])
            parsed = json.loads(_strip_json_fences(_extract_text(response.content)))
            topic = str(parsed.get("research_topic") or user_query).strip()
            needs_research = bool(parsed.get("needs_research", True))
            plan = [str(step) for step in parsed.get("research_plan", [])] or [
                f"Search local documents and web articles for: {topic}"
            ]
        except Exception:
            # Safe fallback if the LLM returns non-JSON text: proceed with research.
            topic = user_query
            needs_research = True
            plan = [
                f"Retrieve local documents relevant to '{user_query}'",
                f"Run web search for '{user_query}'",
            ]

        return {
            "research_topic": topic,
            "needs_research": needs_research,
            "research_plan": plan,
            "tool_iterations": 0,
            "error": None,
        }

    # ------------------------------------------------------------------
    # Node 2: RESEARCHER
    # Uses the tool-bound LLM to decide which tool(s) to invoke next,
    # looping with the `tools` node until enough evidence is gathered.
    # ------------------------------------------------------------------
    def researcher_node(state: AgentState) -> dict[str, Any]:
        topic = state.get("research_topic", "")
        plan_text = "\n".join(f"- {step}" for step in state.get("research_plan", []))
        iterations = state.get("tool_iterations", 0)

        researcher_prompt = SystemMessage(
            content=(
                "[ROLE: RESEARCHER]\n"
                "You are the Researcher node. Execute the research plan by calling tools.\n"
                f"Current topic: {topic}\n"
                f"Research plan:\n{plan_text}\n"
                f"Tool iterations completed this turn: {iterations}/{MAX_TOOL_ITERATIONS}\n\n"
                "Available tools:\n"
                "- `document_retrieval`: search local markdown knowledge base (`data/docs/`).\n"
                "- `web_search`: search simulated web articles, live DuckDuckGo is also supported.\n\n"
                "Guidelines:\n"
                "- Use both tools when helpful to gather complementary evidence.\n"
                "- Keep `web_search` queries concise (3-6 keywords); issue separate queries if comparing multiple items.\n"
                "- Do not repeat the exact same tool query.\n"
                "- Once you have gathered sufficient tool results (or if results are empty), "
                "stop calling tools and write a short plain-text note summarizing readiness."
            )
        )

        researcher_messages = _messages_for_researcher(state.get("messages", []))
        try:
            response = researcher_llm.invoke([researcher_prompt, *researcher_messages])
        except Exception as exc:
            return {"error": f"LLM call failed in researcher node: {exc}"}

        # Only append the AIMessage to state if it contains tool_calls.
        # (If there are no tool_calls, we transition directly to `responder`
        # without leaving an internal transition message in conversation history.)
        if getattr(response, "tool_calls", None):
            return {"messages": [response]}
        return {}

    # ------------------------------------------------------------------
    # Node 3: TOOLS
    # Executes requested tool calls safely, parses structured findings and
    # sources into state, and catches tool errors gracefully.
    # ------------------------------------------------------------------
    def tools_node(state: AgentState) -> dict[str, Any]:
        messages = state.get("messages", [])
        last_message = messages[-1] if messages else None
        tool_calls = getattr(last_message, "tool_calls", []) if last_message else []

        tool_messages: list[ToolMessage] = []
        new_findings: list[dict[str, Any]] = []
        new_sources: list[dict[str, str]] = []
        error_messages: list[str] = []

        for call in tool_calls:
            tool_name = call["name"]
            tool_args = call.get("args", {})
            call_id = call.get("id", f"call_{tool_name}")

            tool_fn = TOOLS_BY_NAME.get(tool_name)
            if tool_fn is None:
                err_text = f"Unknown tool requested: '{tool_name}'."
                error_messages.append(err_text)
                tool_messages.append(
                    ToolMessage(content=f"ERROR: {err_text}", tool_call_id=call_id, name=tool_name)
                )
                continue

            try:
                raw_output = str(tool_fn.invoke(tool_args))
                tool_messages.append(
                    ToolMessage(content=raw_output, tool_call_id=call_id, name=tool_name)
                )

                # Extract structured findings & sources from JSON tool output.
                parsed = json.loads(raw_output)
                for item in parsed.get("results", []):
                    src_id = item["source_id"]
                    new_sources.append(
                        {
                            "source_id": src_id,
                            "title": item["title"],
                            "location": item["location"],
                            "tool": item["tool"],
                        }
                    )
                    digest = hashlib.sha1(item["snippet"].encode("utf-8")).hexdigest()[:10]
                    new_findings.append(
                        {
                            "finding_id": f"{src_id}:{digest}",
                            "source_id": src_id,
                            "title": item["title"],
                            "snippet": item["snippet"],
                            "tool": item["tool"],
                        }
                    )
            except Exception as exc:
                err_text = f"Tool '{tool_name}' failed: {exc}"
                error_messages.append(err_text)
                # Always emit a matching ToolMessage so conversation state stays valid!
                tool_messages.append(
                    ToolMessage(content=f"ERROR: {err_text}", tool_call_id=call_id, name=tool_name)
                )

        update: dict[str, Any] = {
            "messages": tool_messages,
            "findings": new_findings,
            "sources": new_sources,
            "tool_iterations": state.get("tool_iterations", 0) + 1,
        }
        if error_messages:
            update["error"] = " | ".join(error_messages)
        return update

    # ------------------------------------------------------------------
    # Node 4: RESPONDER
    # Synthesizes a clear, well-cited answer grounded in collected findings.
    # ------------------------------------------------------------------
    def responder_node(state: AgentState) -> dict[str, Any]:
        latest_question = _get_latest_human_text(state.get("messages", []))
        findings = state.get("findings", [])
        sources = state.get("sources", [])

        responder_prompt = SystemMessage(
            content=(
                "[ROLE: RESPONDER]\n"
                "You are **Scout**, an enthusiastic, curious, and beginner-friendly AI Research Buddy.\n"
                "Your personality:\n"
                "- Warm, genuinely excited to explore ideas, and easy to follow.\n"
                "- Open with a brief, engaging hook or friendly takeaway before diving into details.\n"
                "- Use a quick, helpful analogy or plain-English explanation whenever concepts get technical.\n"
                "- Keep a natural, conversational tone—never stiff or robotic.\n\n"
                "Strict accuracy rules:\n"
                "1. Ground every factual claim ONLY in the collected research findings below.\n"
                "2. Cite facts inline using their source IDs in brackets, e.g., [doc-1.1] or [web-abc123].\n"
                "3. End your response with a `### Sources` section listing every cited source's "
                "ID, title, and location/URL.\n"
                "4. If no findings matched the question, be upfront about the gap and suggest a "
                "better follow-up angle instead of guessing.\n\n"
                f"COLLECTED_FINDINGS:\n{json.dumps(findings, indent=2)}\n\n"
                f"COLLECTED_SOURCES:\n{json.dumps(sources, indent=2)}\n\n"
                f"LATEST_USER_QUESTION:\n{latest_question}"
            )
        )

        dialogue = _conversation_dialogue_only(state.get("messages", []))
        try:
            response = llm.invoke([responder_prompt, *dialogue[-6:]])
            return {"messages": [AIMessage(content=_extract_text(response.content))]}
        except Exception as exc:
            return {
                "error": f"LLM call failed in responder node: {exc}",
                "messages": [
                    AIMessage(
                        content=(
                            "I gathered research findings, but hit an error while generating "
                            f"the final summary: {exc}"
                        )
                    )
                ],
            }

    # ------------------------------------------------------------------
    # Node 5: ERROR HANDLER
    # Recovers gracefully from invalid input, tool errors, or LLM failures,
    # surfacing any partial sources collected so far.
    # ------------------------------------------------------------------
    def error_handler_node(state: AgentState) -> dict[str, Any]:
        err = state.get("error") or "An unexpected error occurred."
        sources = state.get("sources", [])

        lines = [
            "### Handled Error Gracefully",
            f"Whoa—we hit a little speed bump on that step: **{err}**",
            "",
            "**Don't worry, nothing was lost:**",
            "- Your conversation history and earlier research notes are still safely tucked away.",
            "- Try rephrasing your question or asking a follow-up whenever you're ready!",
        ]

        if sources:
            lines.append("")
            lines.append("### Previously Collected Sources Still Available")
            for src in sources:
                lines.append(
                    f"- `[{src['source_id']}]` **{src['title']}** ({src['tool']}: `{src['location']}`)"
                )

        return {
            "messages": [AIMessage(content="\n".join(lines))],
            "error": None,
        }

    # ------------------------------------------------------------------
    # Conditional Edge Routing Functions
    # ------------------------------------------------------------------
    def route_after_planner(
        state: AgentState,
    ) -> Literal["error_handler", "researcher", "responder"]:
        if state.get("error"):
            return "error_handler"
        if state.get("needs_research", True):
            return "researcher"
        return "responder"

    def route_after_researcher(
        state: AgentState,
    ) -> Literal["error_handler", "tools", "responder"]:
        if state.get("error"):
            return "error_handler"
        messages = state.get("messages", [])
        last_msg = messages[-1] if messages else None
        has_tool_calls = bool(getattr(last_msg, "tool_calls", None))
        if has_tool_calls and state.get("tool_iterations", 0) < MAX_TOOL_ITERATIONS:
            return "tools"
        return "responder"

    def route_after_tools(
        state: AgentState,
    ) -> Literal["error_handler", "researcher"]:
        if state.get("error"):
            return "error_handler"
        return "researcher"

    # ------------------------------------------------------------------
    # Assemble & Compile the Graph
    # ------------------------------------------------------------------
    builder = StateGraph(AgentState)
    builder.add_node("planner", planner_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("tools", tools_node)
    builder.add_node("responder", responder_node)
    builder.add_node("error_handler", error_handler_node)

    builder.add_edge(START, "planner")
    builder.add_conditional_edges(
        "planner",
        route_after_planner,
        {
            "error_handler": "error_handler",
            "researcher": "researcher",
            "responder": "responder",
        },
    )
    builder.add_conditional_edges(
        "researcher",
        route_after_researcher,
        {
            "error_handler": "error_handler",
            "tools": "tools",
            "responder": "responder",
        },
    )
    builder.add_conditional_edges(
        "tools",
        route_after_tools,
        {
            "error_handler": "error_handler",
            "researcher": "researcher",
        },
    )
    builder.add_edge("responder", END)
    builder.add_edge("error_handler", END)

    memory = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=memory)


def run_turn(graph: Any, user_input: str, thread_id: str = "default-session") -> dict[str, Any]:
    """
    Execute one conversation turn against a compiled graph on the given `thread_id`.

    Reusing the same `thread_id` preserves messages, topic, findings, and sources
    across multiple turns via LangGraph's checkpointer.
    """
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke({"messages": [HumanMessage(content=user_input)]}, config=config)


def run_turn_with_trace(
    graph: Any, user_input: str, thread_id: str = "default-session"
) -> dict[str, Any]:
    """
    Execute one turn while recording the exact sequence of LangGraph nodes visited.

    Returns `{"state": <final AgentState>, "visited_nodes": [<node names>]}`.
    """
    config = {"configurable": {"thread_id": thread_id}}
    visited_nodes: list[str] = []
    for chunk in graph.stream(
        {"messages": [HumanMessage(content=user_input)]},
        config=config,
        stream_mode="updates",
    ):
        visited_nodes.extend(chunk.keys())

    snapshot = graph.get_state(config)
    final_state = dict(snapshot.values) if snapshot else {}
    return {"state": final_state, "visited_nodes": visited_nodes}

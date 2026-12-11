# LangGraph Architecture and State Management

LangGraph is a framework built on top of LangChain for designing stateful, cyclic, multi-actor LLM workflows as directed graphs. Unlike linear chains (DAGs), LangGraph explicitly supports loops, branching via conditional edges, and persistent state across turns.

## Core Concepts
1. **State (`TypedDict` or Pydantic)**: A shared data structure passed from node to node. Fields can specify *reducers* (such as `add_messages` or `operator.add`) to append new updates instead of overwriting previous values.
2. **Nodes**: Python functions (or runnables) that receive the current state and return a dictionary of state updates.
3. **Edges & Conditional Edges**: Normal edges define deterministic transitions (`A -> B`), while conditional edges call a routing function on the current state to choose the next node dynamically (e.g., calling tools vs. answering the user).
4. **Checkpointers (`MemorySaver`, `SqliteSaver`)**: Persist state snapshots keyed by `thread_id`. This enables multi-turn conversations, pause/resume (human-in-the-loop), and time-travel debugging.

## When to Use LangGraph
LangGraph is ideal when an agent needs iterative reasoning: planning a query, calling tools, inspecting results, retrying or refining a search, and synthesizing a grounded final answer.

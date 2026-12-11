# Evaluating AI Research Agents

Evaluating stateful AI agents requires testing both final answer quality and intermediate graph execution paths.

## Key Evaluation Dimensions
1. **Tool Selection Accuracy**: Did the agent choose the right tool (e.g., local docs vs. web search) with valid arguments?
2. **State Persistence**: Across multi-turn conversations, does the agent remember prior topics, findings, and cited sources without re-asking the user?
3. **Graceful Error Handling**: When a tool times out, receives malformed input, or returns zero results, does the agent recover gracefully instead of crashing?
4. **Groundedness & Citation Fidelity**: Are all claims in the final response backed by retrieved tool outputs, with accurate source links?

## Practical Testing Strategy
Use deterministic mock LLMs or recorded fixtures in unit tests to verify graph routing, reducers, and error recovery quickly, then run end-to-end smoke tests against a live LLM such as Gemini.

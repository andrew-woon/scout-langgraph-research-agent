# Retrieval-Augmented Generation (RAG) Patterns

Retrieval-Augmented Generation (RAG) grounds language model responses in external documents rather than relying solely on parametric memory, reducing hallucinations and enabling up-to-date, cited answers.

## Common RAG Architectures
1. **Naive RAG**: Embeds a user query, retrieves top-k text chunks by similarity, and inserts them into the prompt. Fast to build, but struggles with multi-hop questions.
2. **Agentic RAG**: Wraps retrieval as a tool inside an agent loop. The agent can rewrite queries, combine local document retrieval with web search, and decide when it has gathered enough evidence.
3. **Hybrid Search**: Combines keyword matching (e.g., BM25 / TF scoring) with semantic vector similarity so exact terms, identifiers, and concepts are all matched reliably.

## Best Practices for Citations
- Attach metadata (`source_id`, `title`, `file_path` or `url`) to every retrieved chunk.
- Instruct the synthesis step to map claims to explicit source IDs (e.g., `[doc-1]`).
- Deduplicate sources in agent state across conversation turns so follow-up questions keep consistent references.

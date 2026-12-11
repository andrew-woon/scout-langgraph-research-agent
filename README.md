# LangGraph Stateful Research Agent

A beginner-friendly, modular AI research agent built with **Python**, **LangGraph**, and **Google Gemini** (`langchain-google-genai`). It demonstrates multi-step reasoning, tool calling, multi-turn state persistence, source citations, and graceful error recovery.

---

## Features

- **5-Node LangGraph Workflow** (`src/graph.py`):
  1. `planner` — Validates input, manages per-turn state resets, and decides whether fresh research is needed or existing findings can answer a follow-up.
  2. `researcher` — Uses tool-bound Gemini (or `DemoResearchLLM`) to select tools iteratively.
  3. `tools` — Executes `document_retrieval` and `web_search`, parses structured findings/sources into state, and catches tool exceptions safely.
  4. `responder` — Synthesizes grounded answers with inline citations (`[doc-1.1]`, `[web-1]`) and a `Sources` section.
  5. `error_handler` — Recovers cleanly from empty inputs or tool failures without corrupting the conversation thread.
- **2 Research Tools** (`src/tools.py`):
  - `document_retrieval`: Searches local markdown files in `data/docs/`.
  - `web_search`: Performs **live online search via DuckDuckGo (`ddgs`)** by default (with an `--offline-search` / `--demo` simulated fallback and a `simulate_error` trigger to test error recovery).
- **Multi-Turn State Persistence** (`src/state.py`):
  - Uses LangGraph `MemorySaver` keyed by `thread_id` plus custom reducers (`merge_findings`, `merge_sources`, `add_messages`).
- **Offline Demo Mode (`--demo`)**:
  - Includes `DemoResearchLLM` (`src/llm.py`) so tests and offline demos run without needing an API key or network call.

---

## Project Structure

```text
langgraph-research-agent/
├── data/docs/               # Local markdown knowledge base
├── src/
│   ├── state.py             # AgentState TypedDict and custom reducers
│   ├── tools.py             # web_search & document_retrieval tools
│   ├── llm.py               # Gemini LLM factory + offline DemoResearchLLM
│   └── graph.py             # LangGraph nodes, conditional edges, and MemorySaver
├── tests/
│   └── test_agent.py        # Pytest suite (tools, multi-turn state, error recovery)
├── main.py                  # Interactive CLI & scripted 3-turn demo
├── app.py                   # Browser Web Chat UI server (FastAPI)
├── web/index.html           # Scout Web UI (chat + live node graph + sources sidebar)
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variable template
└── README.md                # Setup and usage guide
```

---

## Setup Instructions (Windows PowerShell)

### 1. Open the project folder and activate the virtual environment

```powershell
cd your-path\langgraph-research-agent
.\.venv\Scripts\Activate.bat
```

*(If creating a fresh environment from scratch instead: `python -m venv .venv`, activate it, then run `pip install -r requirements.txt`.)*

### 2. Configure your free Google Gemini API key

1. Visit [Google AI Studio](https://aistudio.google.com/app/apikey) and create a free API key.
2. Copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
3. Open `.env` and replace `your_gemini_api_key_here` with your key:
   ```env
   GOOGLE_API_KEY=AIza...your_key...
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```

---

## How to Run

### Option A: Browser Web Chat UI (Recommended for Live Demos)
Launches **Scout** in your browser with live node-path visualization, persisted state sidebar, and clickable sources:
```powershell
python app.py
```
*(In Command Prompt `cmd`: `.venv\Scripts\activate.bat` then `python app.py`. Add `--demo` for offline mode or `--offline-search` to use simulated web results.)*

### Option B: Interactive CLI Mode with Google Gemini + Live Online Search
```powershell
python main.py
```

### Option C: Interactive CLI Mode Offline (No API Key or Internet Needed)
```powershell
python main.py --demo
```
*(Or use `python main.py --offline-search` to run live Gemini with the simulated offline web index.)*

### Option D: Automated 3-Turn Scripted Demo (CLI)
Runs a 3-turn walkthrough showing multi-step tool calls, state reuse across turns, and graceful error handling:
```powershell
python main.py --scripted-demo
```

### Useful Interactive Commands
- `/state` — Inspect the persisted `research_topic`, findings count, and saved sources in the current `thread_id`.
- `/new` — Start a fresh conversation thread.
- Include `simulate_error` in any query (e.g., `simulate_error grid storage`) to trigger and observe the `error_handler` node.
- `exit` — Quit the CLI.

---

## Running Tests

```powershell
pytest -v
```

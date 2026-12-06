# 🕸️ LangGraph: From Workflows to an MCP-Powered Agentic Chatbot

> A hands-on progression through **LangGraph**, from simple stateful graphs to a streaming, multi-threaded, persistent Streamlit chatbot that calls **tools** and remote **MCP servers**, all running on a self-hosted LLM.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-000000?style=for-the-badge&logo=ollama&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![MCP](https://img.shields.io/badge/MCP-Model%20Context%20Protocol-6E56CF?style=for-the-badge)

---

## 📌 Overview

This repository documents how I learned to build **agentic AI systems with LangGraph**, one concept at a time. Each numbered notebook adds a new core idea: state, LLM nodes, prompt chaining, parallel fan-out and fan-in, conditional routing, iterative loops, memory, and tools. The work comes together in a **production-style chatbot** with:

- ⚡ **Token streaming** to a Streamlit chat UI
- 🧵 **Multiple conversation threads** with a sidebar to switch between them
- 💾 **Persistent memory** through LangGraph's SQLite checkpointer
- 🛠️ **Tool calling**: web search (DuckDuckGo), stock prices (Alpha Vantage), and a calculator
- 🔌 **MCP integration**: tools loaded at runtime from a remote **FastMCP** expense-tracker server over streamable HTTP ([test_remote_mcp_server](https://github.com/aloksingh017/test_remote_mcp_server))

Every LLM call goes through an **OpenAI-compatible endpoint** (`ChatOpenAI` with a custom `base_url`), so it runs against a local or self-hosted **Ollama** model, or any OpenAI-compatible server, with no vendor lock-in.

## 🧭 Learning path

| # | Notebook / script | LangGraph concept | What it builds |
|---|---|---|---|
| 1 | [`1_bmi_workflow.ipynb`](1_bmi_workflow.ipynb) | `StateGraph`, `TypedDict` state, sequential edges | BMI calculator → category labeller (no LLM) |
| 2 | [`2_simple_llm_workflow.ipynb`](2_simple_llm_workflow.ipynb) | LLM as a graph node | Single-node question answering |
| 3 | [`3_pompt_chaining.ipynb`](3_pompt_chaining.ipynb) | Prompt chaining | Blog **outline → full blog** generator |
| 4 | [`4_parallel_workflow.ipynb`](4_parallel_workflow.ipynb) | Parallel fan-out / fan-in | Cricket batsman stats (strike rate, balls per boundary, boundary %) computed in parallel, then an LLM summary |
| 5 | [`5_UPSC_essay_workflow.ipynb`](5_UPSC_essay_workflow.ipynb) | Parallel LLM nodes, **structured output** (Pydantic), **reducers** (`operator.add`) | UPSC essay grader: language, analysis and clarity evaluators score in parallel → aggregated feedback and average score |
| 6 | [`6_quadratic_equation_workflow.ipynb`](6_quadratic_equation_workflow.ipynb) | **Conditional edges** | Quadratic solver that routes on the discriminant (real / repeated / no real roots) |
| 7 | [`7_review_reply_workflow.ipynb`](7_review_reply_workflow.ipynb) | Conditional routing + structured output | Customer-review responder: sentiment → (positive reply) or (diagnose issue type, tone and urgency → empathetic resolution) |
| 8 | [`8_X_post_generator.ipynb`](8_X_post_generator.ipynb) | **Iterative loops** (generator–evaluator–optimizer) | X/Twitter post generator that critiques and rewrites until approved or `max_iteration` is reached |
| 9 | [`9_basic_chatbot.ipynb`](9_basic_chatbot.ipynb) | `add_messages`, `InMemorySaver` | Chatbot with conversational memory per `thread_id` |
| 10 | [`10_persistence.ipynb`](10_persistence.ipynb) | Checkpointing, `get_state`, `get_state_history` | Inspecting and replaying graph state across threads |
| 11 | [`11_tools.ipynb`](11_tools.ipynb) | `@tool`, `bind_tools`, `ToolNode`, `tools_condition` | ReAct-style agent with search, stock price and calculator tools |
| 12 | [`12_mcp.py`](12_mcp.py) | `MultiServerMCPClient` (langchain-mcp-adapters), async graph | Expense assistant that uses tools from a **remote MCP server** |
| — | [`chatbot/`](chatbot/) | Streaming, threads, SQLite persistence, tools, MCP | Full Streamlit chatbot (see below) |

## 🏗️ Chatbot architecture

```mermaid
flowchart LR
    U[👤 User] -->|chat_input| UI[Streamlit UI<br/>streamlit_frontend_mcp.py]
    UI -->|astream, stream_mode=messages| G
    subgraph G[LangGraph agent · langgraph_mcp_backend.py]
        S((START)) --> C[chat_node<br/>LLM + tool instructions]
        C -->|tools_condition| T[ToolNode]
        T --> C
    end
    C <-->|OpenAI-compatible API| L[(Self-hosted LLM<br/>Ollama / vLLM)]
    T --> DDG[DuckDuckGo search]
    T --> AV[Alpha Vantage<br/>stock price]
    T -->|streamable HTTP| MCP[Remote FastMCP server<br/>add_expense · list_expenses · summarize]
    G <-->|AsyncSqliteSaver| DB[(SQLite checkpoints<br/>chatbot_mcp.db)]
    UI -->|retrieve_all_threads| DB
```

### How the chatbot evolved

The `chatbot/` folder keeps each stage as its own frontend and backend pair, so you can see what each step adds:

| Frontend | Backend | Adds |
|---|---|---|
| `streamlit_fronted.py` | `langgraph_backend.py` | Basic chat UI with in-memory checkpointer |
| `streamlit_frontend_streaming.py` | `langgraph_backend.py` | Token-by-token streaming (`stream_mode="messages"`) |
| `streamlit_frontend_database.py` | `langgraph_database_backend.py` | **SQLite persistence** (`SqliteSaver`), multiple threads, "New Chat" button, conversation sidebar |
| `streamlit_frontend_threading.py` | `langgraph_tool_backend.py` | **Tool calling** (search, stocks, calculator) with SQLite-persisted threads |
| `streamlit_frontend_mcp.py` | `langgraph_mcp_backend.py` | **MCP tools** + async graph (`AsyncSqliteSaver`) on a background event loop, with live "🔧 Using `tool`…" status indicators |

### Engineering highlights

- **Tool calling for models without native function calling.** Some self-hosted models return the tool call as JSON text instead of structured `tool_calls`. `normalize_tool_call_message()` finds the first valid `{"name": ..., "arguments": ...}` object in the response, using `json.JSONDecoder.raw_decode`, and turns it into a proper `AIMessage.tool_calls` entry, so `ToolNode` and `tools_condition` work unchanged.
- **Tool schemas in the system prompt.** `build_tool_instructions()` writes each tool's name, description and JSON args schema into the system prompt. That includes MCP tools discovered at runtime.
- **Async MCP inside a synchronous UI.** Streamlit reruns synchronously, so the MCP backend runs a dedicated asyncio event loop on a daemon thread (`run_coroutine_threadsafe`). Streamed chunks travel back to the UI through a `queue.Queue`.
- **Graceful degradation.** If the MCP server can't be reached, `load_mcp_tools()` returns an empty list and the chatbot keeps working with its local tools.
- **Flexible configuration.** The model, base URL and API key are read from `OPENAI_*` or `OLLAMA_*` environment variables, and `/v1` is added to the base URL automatically.

## 🧰 Tech stack

| Layer | Tools |
|---|---|
| Orchestration | LangGraph (`StateGraph`, `ToolNode`, `tools_condition`, checkpointers) |
| LLM interface | LangChain `ChatOpenAI` → OpenAI-compatible endpoint (Ollama, `qwen2.5-coder:32b`) |
| Structured output | Pydantic models with `with_structured_output` |
| Tools | `DuckDuckGoSearchRun`, Alpha Vantage REST API, custom `@tool` functions |
| MCP | `langchain-mcp-adapters` (`MultiServerMCPClient`), remote FastMCP server |
| Persistence | `InMemorySaver`, `SqliteSaver`, `AsyncSqliteSaver` (aiosqlite) |
| UI | Streamlit chat components (`st.chat_message`, `st.write_stream`, `st.status`) |

## 📁 Project structure

```
langGraph/
├── 1_bmi_workflow.ipynb               # Sequential graph
├── 2_simple_llm_workflow.ipynb        # LLM node
├── 3_pompt_chaining.ipynb             # Prompt chaining
├── 4_parallel_workflow.ipynb          # Parallel fan-out / fan-in
├── 5_UPSC_essay_workflow.ipynb        # Parallel LLM evaluators + reducers
├── 6_quadratic_equation_workflow.ipynb# Conditional edges
├── 7_review_reply_workflow.ipynb      # Conditional routing + structured output
├── 8_X_post_generator.ipynb           # Iterative generate–evaluate–optimize loop
├── 9_basic_chatbot.ipynb              # Chat memory
├── 10_persistence.ipynb               # Checkpoints & state history
├── 11_tools.ipynb                     # Tool-calling agent
├── 12_mcp.py                          # Remote MCP client agent (async)
├── chatbot_async.py                   # Script version of the tool-calling agent
├── aws.md                             # Notes from AWS Summit Mumbai (agentic AI in production)
├── requirements.txt                   # Python dependencies
├── .env.example                       # Environment variable template
└── chatbot/
    ├── langgraph_backend.py           # Basic chat graph (InMemorySaver)
    ├── langgraph_database_backend.py  # + SqliteSaver persistence
    ├── langgraph_tool_backend.py      # + tools
    ├── langgraph_mcp_backend.py       # + MCP tools, async
    ├── streamlit_fronted.py
    ├── streamlit_frontend_streaming.py
    ├── streamlit_frontend_database.py
    ├── streamlit_frontend_threading.py
    └── streamlit_frontend_mcp.py
```

## 🚀 Getting started

### Prerequisites

- Python **3.12+** (some notebooks use f-strings with nested quotes, which need 3.12)
- An OpenAI-compatible LLM endpoint, for example [Ollama](https://ollama.com) running locally

### 1. Clone and install

```bash
git clone https://github.com/aloksingh017/langGraph.git
cd langGraph
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables

Copy the template and fill in your values. `.env` is git-ignored, so secrets stay out of the repo.

```bash
cp .env.example .env
```

```env
# LLM: any OpenAI-compatible endpoint, e.g. Ollama
OLLAMA_MODEL=qwen2.5-coder:32b
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_API_KEY=ollama

# Stock price tool (free key: https://www.alphavantage.co/support/#api-key)
ALPHA_VANTAGE_API_KEY=your_key_here
```

The notebook outputs were produced with **`qwen2.5-coder:32b` served by Ollama** (`ollama pull qwen2.5-coder:32b`). Any chat model you've pulled will work, and smaller models are fine for the early notebooks.

`12_mcp.py` and the MCP chatbot backend also accept `OPENAI_MODEL_NAME`, `OPENAI_BASE_URL` and `OPENAI_API_KEY`, so you can point them at any other OpenAI-compatible server.

### 3. Run the notebooks

```bash
jupyter notebook
```

Open the notebooks in order, from `1_` to `11_`.

### 4. Run the chatbot

```bash
cd chatbot
streamlit run streamlit_frontend_mcp.py      # full version: tools + MCP + persistence
# or an earlier stage:
streamlit run streamlit_frontend_database.py # persistence + threads
```

### 5. Run the MCP agent from the command line

```bash
python 12_mcp.py
```

It connects to the remote expense MCP server, then adds an expense and lists that month's expenses in one natural-language request.

## 💬 Example interactions

From the notebook outputs:

| Notebook | Input | Output (excerpt) |
|---|---|---|
| 1 BMI | `weight=70, height=1.73` | `bmi: 23.39` |
| 4 Parallel | `runs=100, balls=60, fours=10, sixes=5` | *"…exceptional hitting power with a strike rate of 166.67…boundaries every 4 balls…"* |
| 5 UPSC essay | Two sample essays | Average scores of **7.67** and **4.33** out of 10, with combined feedback |
| 11 Tools | *"What is the stock price of apple"* | Model emits `{"name": "get_stock_price", "arguments": {"symbol": "AAPL"}}` |

## 🔭 Future work

- Pin dependency versions (`pyproject.toml` / lock file)
- Add human-in-the-loop approval (`interrupt`) before tools with side effects
- Add a RAG tool over uploaded documents
- Trace and evaluate runs with LangSmith

## 👤 Author

**Alok Kumar Singh**, AI Engineer (LLMs · Agentic AI · RAG)
[GitHub](https://github.com/aloksingh017) · [LinkedIn](https://www.linkedin.com/in/aloksingh017/)

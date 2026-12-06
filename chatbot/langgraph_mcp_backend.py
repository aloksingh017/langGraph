from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool, BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from pathlib import Path
import aiosqlite
import requests
import asyncio
import threading
import os
import json
import re
import uuid


_ASYNC_LOOP = asyncio.new_event_loop()
_ASYNC_THREAD = threading.Thread(target=_ASYNC_LOOP.run_forever, daemon=True)
_ASYNC_THREAD.start()


def _submit_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, _ASYNC_LOOP)


def run_async(coro):
    return _submit_async(coro).result()


def submit_async_task(coro):
    return _submit_async(coro)


def load_env_file() -> None:
    env_candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent / ".env",
        Path(__file__).resolve().parent.parent / ".env",
    ]
    env_path = next((path for path in env_candidates if path.exists()), None)
    if env_path is None:
        return

    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        cleaned_value = value.strip()
        if len(cleaned_value) >= 2 and cleaned_value[0] == cleaned_value[-1] and cleaned_value[0] in {"'", '"'}:
            cleaned_value = cleaned_value[1:-1]
        os.environ.setdefault(key.strip(), cleaned_value)


def resolve_model_config() -> tuple[str, str, str]:
    model_name = os.getenv("OPENAI_MODEL_NAME") or os.getenv("OLLAMA_MODEL")
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("OLLAMA_BASE_URL")
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OLLAMA_API_KEY") or "ollama"

    if not model_name:
        raise RuntimeError(
            "Missing OPENAI_MODEL_NAME or OLLAMA_MODEL. Add one to your environment or the project's .env file."
        )

    if not base_url:
        raise RuntimeError(
            "Missing OPENAI_BASE_URL or OLLAMA_BASE_URL. Add one to your environment or the project's .env file."
        )

    normalized_base_url = base_url.rstrip("/")
    if not normalized_base_url.endswith("/v1"):
        normalized_base_url = f"{normalized_base_url}/v1"

    return model_name, normalized_base_url, api_key


def get_checkpoint_db_path() -> Path:
    return Path(__file__).resolve().parent / "chatbot_mcp.db"


load_env_file()
model_name, base_url, api_key = resolve_model_config()

llm = ChatOpenAI(
    model=model_name,
    base_url=base_url,
    api_key=api_key,
    temperature=0,
)

search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage with API key in the URL.
    """
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey={api_key}"
    r = requests.get(url)
    return r.json()


client = MultiServerMCPClient(
    {
        "expense": {
            "transport": "streamable_http",
            "url": "https://splendid-gold-dingo.fastmcp.app/mcp",
        }
    }
)


def load_mcp_tools() -> list[BaseTool]:
    try:
        return run_async(client.get_tools())
    except Exception:
        return []


mcp_tools = load_mcp_tools()
tools = [search_tool, get_stock_price, *mcp_tools]


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def build_tool_instructions(tool_list: list[BaseTool]) -> str:
    lines = [
        "You can use the following tools when needed.",
        "If a tool is needed, respond with only one JSON object and no extra text.",
        'The JSON format must be: {"name": "tool_name", "arguments": {"arg": "value"}}',
        "Do not wrap the JSON in markdown fences.",
        "After a tool result is provided, answer the user normally.",
        "",
        "Available tools:",
    ]

    for current_tool in tool_list:
        schema = getattr(current_tool, "args_schema", None)
        schema_json = ""
        if schema is not None:
            if hasattr(schema, "model_json_schema"):
                schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=True)
            elif isinstance(schema, dict):
                schema_json = json.dumps(schema, ensure_ascii=True)
        lines.append(f"- {current_tool.name}: {current_tool.description}")
        if schema_json:
            lines.append(f"  Args schema: {schema_json}")

    return "\n".join(lines)


SYSTEM_PROMPT = (
    "You are a helpful assistant. "
    "Use tools only when the user explicitly asks for live data, expense records, a lookup, or a calculation. "
    "If no tool is needed, answer directly.\n\n"
    f"{build_tool_instructions(tools)}"
)


def extract_tool_payload(content: str) -> dict | None:
    decoder = json.JSONDecoder()
    tool_names = {current_tool.name for current_tool in tools}

    for match in re.finditer(r"\{", content):
        try:
            payload, _ = decoder.raw_decode(content[match.start():])
        except json.JSONDecodeError:
            continue

        if not isinstance(payload, dict):
            continue

        tool_name = payload.get("name")
        arguments = payload.get("arguments")
        if tool_name in tool_names and isinstance(arguments, dict):
            return payload

    return None


def normalize_tool_call_message(message: AIMessage) -> AIMessage:
    if getattr(message, "tool_calls", None):
        return message

    if not isinstance(message.content, str):
        return message

    payload = extract_tool_payload(message.content)
    if payload is None:
        return message

    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": payload["name"],
                "args": payload["arguments"],
                "id": f"call_{uuid.uuid4().hex}",
                "type": "tool_call",
            }
        ],
        additional_kwargs=message.additional_kwargs,
        response_metadata=message.response_metadata,
    )


async def chat_node(state: ChatState):
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    response = await llm.ainvoke(messages)
    response = normalize_tool_call_message(response)
    return {"messages": [response]}


tool_node = ToolNode(tools) if tools else None


async def _init_checkpointer():
    conn = await aiosqlite.connect(database=str(get_checkpoint_db_path()))
    return AsyncSqliteSaver(conn)


checkpointer = run_async(_init_checkpointer())

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")

if tool_node:
    graph.add_node("tools", tool_node)
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")
else:
    graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)


async def _alist_threads():
    all_threads = set()
    async for checkpoint in checkpointer.alist(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)


def retrieve_all_threads():
    return run_async(_alist_threads())

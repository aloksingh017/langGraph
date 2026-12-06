from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages

from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
import sqlite3
import requests
import json
import uuid
import os
import re
from pathlib import Path
from typing import TypedDict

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
        os.environ.setdefault(key.strip(), value.strip())


def get_checkpoint_db_path() -> Path:
    return Path(__file__).resolve().parent / "chatbot.db"


load_env_file()

ollama_model = os.getenv("OLLAMA_MODEL")
ollama_base_url = os.getenv("OLLAMA_BASE_URL")

if not ollama_model:
    raise RuntimeError(
        "Missing OLLAMA_MODEL. Add it to your environment or the project's .env file."
    )

if not ollama_base_url:
    raise RuntimeError(
        "Missing OLLAMA_BASE_URL. Add it to your environment or the project's .env file."
    )

model = ChatOpenAI(
    model=ollama_model,
    base_url=f"{ollama_base_url}/v1",
    api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
    temperature=0,
)



llm = model

SYSTEM_PROMPT = (
    "You are a helpful assistant. "
    "Only use tools when the user explicitly asks for external data, a lookup, "
    "or a calculation. "
    "For greetings, casual conversation, writing help, or general reasoning that "
    "does not require a tool, respond directly without calling any tool."
)

# Tools
search_tool = DuckDuckGoSearchRun(region="us-en")

@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}
        
        return {"first_num": first_num, "second_num": second_num, "operation": operation, "result": result}
    except Exception as e:
        return {"error": str(e)}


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


# Make tool list
tools = [get_stock_price, calculator, search_tool]

# Make the LLM tool- aware
llm_with_tools = llm.bind_tools(tools)


# state
class ChatState(TypedDict):
    messages : Annotated[list[BaseMessage], add_messages]


def extract_tool_payload(content: str) -> dict | None:
    decoder = json.JSONDecoder()
    tool_names = {tool.name for tool in tools}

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
    """Convert JSON or mixed text tool-call output into structured tool_calls."""
    if getattr(message, "tool_calls", None):
        return message

    if not isinstance(message.content, str):
        return message

    payload = extract_tool_payload(message.content)
    if payload is None:
        return message

    tool_name = payload.get("name")
    arguments = payload.get("arguments")
    if not isinstance(arguments, dict):
        return message

    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": tool_name,
                "args": arguments,
                "id": f"call_{uuid.uuid4().hex}",
                "type": "tool_call",
            }
        ],
        additional_kwargs=message.additional_kwargs,
        response_metadata=message.response_metadata,
    )

# graph nodes
def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call."""
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    response = normalize_tool_call_message(llm_with_tools.invoke(messages))
    return {"messages": [response]}

tool_node = ToolNode(tools)  # Executes tool calls

# checkpointer
conn = sqlite3.connect(database=str(get_checkpoint_db_path()), check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

# graph structure
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)


graph.add_edge(START, "chat_node")

# If the LLM asked for a tool, go to ToolNode; else finish
graph.add_conditional_edges("chat_node", tools_condition)

graph.add_edge("tools", "chat_node") 


chatbot = graph.compile(checkpointer= checkpointer)


def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)

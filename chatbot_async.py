from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph.message import add_messages
from dotenv import load_dotenv

from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool

import requests
import json
import uuid


import os
from pathlib import Path
from typing import TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

env_path = Path(".env")
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())

model = ChatOpenAI(
    model=os.getenv("OLLAMA_MODEL"),
    base_url=f"{os.getenv('OLLAMA_BASE_URL')}/v1",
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


def normalize_tool_call_message(message: AIMessage) -> AIMessage:
    """Convert JSON tool-call text into structured tool_calls for ToolNode."""
    if getattr(message, "tool_calls", None):
        return message

    if not isinstance(message.content, str):
        return message

    try:
        payload = json.loads(message.content)
    except json.JSONDecodeError:
        return message

    if not isinstance(payload, dict):
        return message

    tool_name = payload.get("name")
    arguments = payload.get("arguments")
    tool_names = {tool.name for tool in tools}

    if tool_name not in tool_names or not isinstance(arguments, dict):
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

# graph structure
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)


graph.add_edge(START, "chat_node")

# If the LLM asked for a tool, go to ToolNode; else finish
graph.add_conditional_edges("chat_node", tools_condition)

graph.add_edge("tools", "chat_node") 


chatbot = graph.compile()


# Regular chat
out = chatbot.invoke({"messages": [HumanMessage(content="what is the stock price of microsoft? if i buy 50 shares of it. how much total amout will be?")]})

print(out["messages"][-1].content)

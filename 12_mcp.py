import asyncio
import json
import os
import re
import uuid
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_mcp_adapters.client import MultiServerMCPClient


def load_env_file() -> None:
    env_candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent / ".env",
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


load_env_file()
model_name, base_url, api_key = resolve_model_config()

llm = ChatOpenAI(
    model=model_name,
    base_url=base_url,
    api_key=api_key,
    temperature=0,
)

client = MultiServerMCPClient(
    {
        "expense": {
            "transport": "streamable_http",
            "url": "https://splendid-gold-dingo.fastmcp.app/mcp",
        }
    }
)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def build_tool_instructions(tools) -> str:
    lines = [
        "You can use the following tools.",
        "If a tool is needed, respond with only one JSON object and no extra text.",
        'The JSON format must be: {"name": "tool_name", "arguments": {"arg": "value"}}',
        "Do not wrap the JSON in markdown fences.",
        "After a tool result is provided, answer the user normally.",
        "",
        "Available tools:",
    ]

    for tool in tools:
        schema = getattr(tool, "args_schema", None)
        schema_json = ""
        if schema is not None:
            if hasattr(schema, "model_json_schema"):
                schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=True)
            elif isinstance(schema, dict):
                schema_json = json.dumps(schema, ensure_ascii=True)
        lines.append(f"- {tool.name}: {tool.description}")
        if schema_json:
            lines.append(f"  Args schema: {schema_json}")

    return "\n".join(lines)


def extract_tool_payload(content: str, tool_names: set[str]) -> dict | None:
    decoder = json.JSONDecoder()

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


def normalize_tool_call_message(message: AIMessage, tools) -> AIMessage:
    if getattr(message, "tool_calls", None):
        return message

    if not isinstance(message.content, str):
        return message

    payload = extract_tool_payload(message.content, {tool.name for tool in tools})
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


def extract_final_text(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage) and isinstance(message.content, str) and message.content.strip():
            return message.content.strip()
    return "I couldn't generate a response."


async def build_graph():
    tools = await client.get_tools()
    system_prompt = (
        "You are a helpful expense assistant. "
        "Use the available tools only when the user is asking to add, list, or summarize expenses. "
        "If no tool is needed, answer directly.\n\n"
        f"{build_tool_instructions(tools)}"
    )

    async def chat_node(state: ChatState):
        messages = [SystemMessage(content=system_prompt), *state["messages"]]
        response = await llm.ainvoke(messages)
        response = normalize_tool_call_message(response, tools)
        return {"messages": [response]}

    tool_node = ToolNode(tools)

    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")

    return graph.compile()


async def main():
    chatbot = await build_graph()
    result = await chatbot.ainvoke(
        {"messages": [HumanMessage(content="add an expense for food at athiti restraunt on 10 may for 1000 rupees and list down all expense done in may month")]}
    )
    print(extract_final_text(result["messages"]))


if __name__ == "__main__":
    asyncio.run(main())

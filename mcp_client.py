import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Annotated

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import HumanMessage
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from typing_extensions import TypedDict

logger = logging.getLogger(__name__)

# Launch the sibling MCP server with the same Python environment as this client.
server_params = StdioServerParameters(
    command=sys.executable,
    args=[str(Path(__file__).with_name("mcp_server.py"))],
    # MCP stdio launches with a restricted default environment; explicitly pass
    # this opt-in flag so the child server can apply its temporary TLS setting.
    env={
        "WIKIPEDIA_DISABLE_TLS_VERIFY": os.getenv(
            "WIKIPEDIA_DISABLE_TLS_VERIFY", "0"
        )
    },
)

# LangGraph state definition
class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    wikipedia_data: str


async def create_graph(session):
    # Load tools from MCP server
    tools = await load_mcp_tools(session)
    info_tool = next(
        (tool for tool in tools if tool.name == "fetch_wikipedia_info"), None
    )
    if info_tool is None:
        raise RuntimeError("MCP server did not provide fetch_wikipedia_info.")

    # Read credentials from the environment; never keep API keys in source code.
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set OPENAI_API_KEY before starting the client."
        )

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    llm = ChatOpenAI(model=model, api_key=api_key)
    llm_with_tools = llm.bind_tools(tools)

    # Prompt template with user/assistant chat only.
    prompt_template = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a research assistant. A Wikipedia lookup was performed for this "
            "turn. Answer the user's question using the retrieved data below, be clear "
            "about what the source says, and cite its article URL. Do not claim that "
            "Wikipedia is unavailable when lookup data is present. If the returned "
            "summary does not contain enough detail, use the available section tools.",
        ),
        ("system", "Wikipedia lookup data for this question:\n{wikipedia_data}"),
        MessagesPlaceholder("messages")
    ])
    chat_llm = prompt_template | llm_with_tools

    async def wikipedia_node(state: State) -> dict:
        user_message = next(
            (message for message in reversed(state["messages"])
             if isinstance(message, HumanMessage)),
            None,
        )
        if user_message is None:
            raise RuntimeError("No user question was provided for Wikipedia search.")

        query = _format_content(user_message.content)
        result = await info_tool.ainvoke({"query": query})
        if isinstance(result, dict) and result.get("error"):
            raise RuntimeError(f"Wikipedia lookup failed: {result['error']}")

        if isinstance(result, dict):
            wikipedia_data = json.dumps(result, ensure_ascii=False)
        else:
            wikipedia_data = str(result)
        logger.info("Wikipedia lookup completed for query: %s", query)
        return {"wikipedia_data": wikipedia_data}

    async def chat_node(state: State) -> dict:
        response = await chat_llm.ainvoke({
            "messages": state["messages"],
            "wikipedia_data": state["wikipedia_data"],
        })
        if response.tool_calls:
            logger.info(
                "Model requested Wikipedia tools: %s",
                ", ".join(call["name"] for call in response.tool_calls),
            )
        else:
            logger.info("Model answered without requesting an MCP tool")
        return {"messages": [response]}

    # Build LangGraph with tool routing
    graph = StateGraph(State)
    graph.add_node("wikipedia_node", wikipedia_node)
    graph.add_node("chat_node", chat_node)
    graph.add_node("tool_node", ToolNode(tools=tools))
    graph.add_edge(START, "wikipedia_node")
    graph.add_edge("wikipedia_node", "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition, {
        "tools": "tool_node",
        "__end__": END
    })
    graph.add_edge("tool_node", "chat_node")

    return graph.compile(checkpointer=MemorySaver())


def _format_content(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif getattr(block, "type", None) == "text":
                parts.append(getattr(block, "text", ""))
        return "".join(parts)
    return str(content)


async def list_mcp_resources(session):
    """Return the resources advertised by the connected MCP server."""
    response = await session.list_resources()
    return response.resources


async def read_mcp_resource(session, resource_uri: str):
    """Read a resource by its MCP URI."""
    return await session.read_resource(resource_uri)


def _format_resource_result(result) -> str:
    """Format the text contents of an MCP resource for display."""
    parts = []
    for item in result.contents:
        text = getattr(item, "text", None)
        if text is not None:
            parts.append(text)
        else:
            parts.append(str(item))
    return "\n".join(parts)


async def list_mcp_prompts(session):
    """Return the prompts advertised by the connected MCP server."""
    response = await session.list_prompts()
    return response.prompts


async def invoke_mcp_prompt(session, prompt_name: str, arguments: dict | None = None):
    """Request a rendered prompt from the MCP server."""
    return await session.get_prompt(prompt_name, arguments=arguments or {})


def _format_prompt_result(result) -> str:
    """Format the prompt messages returned by an MCP server for terminal output."""
    rendered_messages = []
    for message in result.messages:
        content = message.content
        text = getattr(content, "text", None)
        if text is not None:
            rendered_content = text
        else:
            rendered_content = _format_content(content)
        rendered_messages.append(f"{message.role}: {rendered_content}")
    return "\n\n".join(rendered_messages)


async def handle_mcp_command(session, command: str) -> bool:
    """Handle MCP resource and prompt commands; return False for regular chat."""
    if command == "/resources":
        resources = await list_mcp_resources(session)
        if not resources:
            print("The MCP server does not currently advertise any resources.")
            return True

        print("Available MCP resources:")
        for resource in resources:
            print(f"- {resource.name} ({resource.uri})")
        print("Use /resource <name or URI> to read one.")
        return True

    if command == "/resource" or command.startswith("/resource "):
        parts = command.split(maxsplit=1)
        if len(parts) != 2:
            print("Usage: /resource <name or URI>")
            return True

        requested_resource = parts[1]
        resources = await list_mcp_resources(session)
        resource = next(
            (
                item for item in resources
                if item.name == requested_resource or str(item.uri) == requested_resource
            ),
            None,
        )
        if resource is None:
            print("Resource not found. Use /resources to list available resources.")
            return True

        result = await read_mcp_resource(session, str(resource.uri))
        print(f"\nResource: {resource.name} ({resource.uri})\n")
        print(_format_resource_result(result))
        return True

    if command == "/prompts":
        prompts = await list_mcp_prompts(session)
        if not prompts:
            print("The MCP server does not currently advertise any prompts.")
            return True

        print("Available MCP prompts:")
        for prompt in prompts:
            print(f"- {prompt.name}: {prompt.description or 'No description'}")
            for argument in prompt.arguments or []:
                required = "required" if argument.required else "optional"
                print(f"    {argument.name} ({required}) - {argument.description or ''}")
        return True

    if command == "/prompt" or command.startswith("/prompt "):
        parts = command.split(maxsplit=1)
        if len(parts) != 2:
            print("Usage: /prompt <name>")
            return True

        prompt_name = parts[1]
        prompts = await list_mcp_prompts(session)
        prompt = next((item for item in prompts if item.name == prompt_name), None)
        if prompt is None:
            print(f"Unknown prompt '{prompt_name}'. Use /prompts to list available prompts.")
            return True

        arguments = {}
        for argument in prompt.arguments or []:
            required_label = "required" if argument.required else "optional"
            value = input(
                f"{argument.name} ({required_label})"
                f"{': ' + argument.description if argument.description else ''}: "
            ).strip()
            if value:
                arguments[argument.name] = value
            elif argument.required:
                print(f"'{argument.name}' is required; prompt was not invoked.")
                return True

        result = await invoke_mcp_prompt(session, prompt_name, arguments)
        print("\nRendered MCP prompt:\n")
        print(_format_prompt_result(result))
        return True

    return False


async def main():
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            agent = await create_graph(session)
            print(
                "Wikipedia MCP agent is ready. Use /resources to list resources, "
                "/resource <name or URI> to read one, /prompts to list prompts, "
                "or /prompt <name> to render one."
            )

            while True:
                user_input = input("\nYou: ").strip()
                if user_input.lower() in {"exit", "quit", "q"}:
                    break
                if not user_input:
                    continue

                try:
                    if await handle_mcp_command(session, user_input):
                        continue
                    response = await agent.ainvoke(
                        {"messages": [("user", user_input)]},
                        config={"configurable": {"thread_id": "wiki-session"}},
                    )
                    print("AI:", _format_content(response["messages"][-1].content))
                except Exception:
                    logger.exception("Error handling the request")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nGoodbye.")
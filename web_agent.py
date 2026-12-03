import asyncio
import json
import threading
from contextlib import AsyncExitStack
from concurrent.futures import TimeoutError as FutureTimeoutError

from langchain_core.messages import HumanMessage, SystemMessage
from mcp import ClientSession
from mcp.client.stdio import stdio_client

from mcp_client import (
    _format_content,
    create_graph,
    list_mcp_resources,
    read_mcp_resource,
    server_params,
)


class AgentRunner:
    """Keep async MCP/OpenAI resources on one loop across Streamlit reruns."""

    def __init__(self):
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="wikipedia-mcp-agent",
            daemon=True,
        )
        self._thread.start()
        self._stack = AsyncExitStack()
        self._agent = None
        self._session = None
        self._submit(self._initialize()).result()

    def _run_loop(self):
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _submit(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop)

    async def _initialize(self):
        read, write = await self._stack.enter_async_context(
            stdio_client(server_params)
        )
        session = await self._stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        self._session = session
        self._agent = await create_graph(session)

    async def _invoke(self, prompt, thread_id):
        return await self._agent.ainvoke(
            {"messages": [HumanMessage(content=prompt)]},
            config={"configurable": {"thread_id": thread_id}},
        )

    def invoke(self, prompt, thread_id):
        try:
            return self._submit(self._invoke(prompt, thread_id)).result(timeout=180)
        except FutureTimeoutError as exc:
            raise TimeoutError("The Wikipedia request timed out after 180 seconds.") from exc

    async def _list_resources(self):
        return await list_mcp_resources(self._session)

    def list_resources(self):
        try:
            return self._submit(self._list_resources()).result(timeout=30)
        except FutureTimeoutError as exc:
            raise TimeoutError("Listing MCP resources timed out after 30 seconds.") from exc

    async def _read_resource(self, resource_uri):
        return await read_mcp_resource(self._session, resource_uri)

    def read_resource(self, resource_uri):
        try:
            return self._submit(self._read_resource(resource_uri)).result(timeout=30)
        except FutureTimeoutError as exc:
            raise TimeoutError("Reading the MCP resource timed out after 30 seconds.") from exc

    async def _list_wikipedia_sections(self, topic):
        result = await self._session.call_tool(
            "list_wikipedia_sections",
            {"topic": topic},
        )
        if result.isError:
            error_text = "\n".join(
                getattr(item, "text", str(item)) for item in result.content
            )
            raise RuntimeError(error_text or "Failed to list Wikipedia sections.")

        payload = "\n".join(
            getattr(item, "text", "") for item in result.content
        )
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise RuntimeError("The sections tool returned invalid JSON.") from exc
        if data.get("error"):
            raise RuntimeError(data["error"])
        return data.get("sections", [])

    def list_wikipedia_sections(self, topic):
        try:
            return self._submit(self._list_wikipedia_sections(topic)).result(timeout=60)
        except FutureTimeoutError as exc:
            raise TimeoutError("Listing Wikipedia sections timed out after 60 seconds.") from exc

    async def _list_prompts(self):
        response = await self._session.list_prompts()
        return response.prompts

    def list_prompts(self):
        try:
            return self._submit(self._list_prompts()).result(timeout=30)
        except FutureTimeoutError as exc:
            raise TimeoutError("Listing MCP prompts timed out after 30 seconds.") from exc

    async def _invoke_prompt(self, prompt_name, arguments, thread_id):
        result = await self._session.get_prompt(prompt_name, arguments=arguments)
        prompt_text = "\n\n".join(
            f"{message.role}: {_format_content(message.content)}"
            for message in result.messages
        )
        query = arguments.get("topic") or " ".join(
            str(value) for value in arguments.values() if value
        )
        if not query:
            query = prompt_text

        # Treat the server-rendered prompt as task instructions, then provide
        # its argument (such as the topic) as the human query for Wikipedia lookup.
        return await self._agent.ainvoke(
            {
                "messages": [
                    SystemMessage(content=f"Follow this MCP prompt:\n\n{prompt_text}"),
                    HumanMessage(content=query),
                ]
            },
            config={"configurable": {"thread_id": thread_id}},
        )

    def invoke_prompt(self, prompt_name, arguments, thread_id):
        try:
            return self._submit(
                self._invoke_prompt(prompt_name, arguments, thread_id)
            ).result(timeout=180)
        except FutureTimeoutError as exc:
            raise TimeoutError("The MCP prompt request timed out after 180 seconds.") from exc

    async def _shutdown(self):
        await self._stack.aclose()

    def close(self):
        if self._loop.is_closed():
            return
        self._submit(self._shutdown()).result(timeout=15)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=15)
        self._loop.close()


_runner = None
_runner_lock = threading.Lock()


def get_agent_runner():
    global _runner
    if _runner is None:
        with _runner_lock:
            if _runner is None:
                _runner = AgentRunner()
    return _runner

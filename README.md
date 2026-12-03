# Wikipedia MCP Server and Chat UI

A local MCP server exposing Wikipedia search, article sections, and section-content tools, plus a `highlight_sections_prompt` prompt. The terminal client and Streamlit UI connect an OpenAI model to the server's tools.

## Setup

From this directory, create the environment and install dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set an OpenAI API key to use the AI chat client or browser UI. Keep the key out of source control:

```sh
export OPENAI_API_KEY="your-key"
```

The model defaults to `gpt-4o-mini`; set `OPENAI_MODEL` to use another supported model. The MCP Inspector and direct MCP prompt/tool tests do not require an OpenAI key.

## Run the terminal client

Start the client from this directory after setting `OPENAI_API_KEY`:

```sh
.venv/bin/python mcp_client.py
```

At the `You:` prompt:

- Enter a normal question to have the agent look up Wikipedia information and answer it.
- Enter `/resources` to list server resources, or `/resource suggested_titles` to read the suggested topic list.
- Enter `/prompts` to list the MCP server's prompts and their arguments.
- Enter `/prompt highlight_sections_prompt` to invoke the prompt. The client asks for its `topic` argument and displays the rendered prompt messages.
- Enter `quit` or `exit` to stop the client.

Prompt invocation asks the MCP server to render a prompt; it does not, by itself, send that rendered text to the OpenAI model. To execute the instructions with the chat agent, copy the displayed prompt text and submit it as a normal chat message. Or ask the agent a normal question about the topic directly.

## Run the browser chat UI

```sh
source .venv/bin/activate
WIKIPEDIA_DISABLE_TLS_VERIFY=1 streamlit run app.py
```

Streamlit opens the local chat interface in a browser. It connects to the MCP server over stdio and uses the OpenAI agent to research selected topics or normal chat questions.

To use the suggested topics, expand **Choose a topic from an MCP resource**. The app reads the selected resource and offers its entries in the **Topic** selector. Then choose an action:

- **Search Wikipedia** asks the AI agent for an overview of the selected topic and a source URL.
- **List article sections** calls the Wikipedia sections tool and displays the article's section titles.
- **Read about topic with prompt** invokes the selected MCP prompt with that topic and sends the rendered instructions to the AI agent.

The current `suggested_titles` resource reads topics from `suggested_titles.txt`. The separate **Run an MCP prompt** panel remains available for invoking a prompt with manually entered arguments. These AI actions require an OpenAI API key; Wikipedia lookups also require network access. The server terminal logs prompt and tool requests.

## Test all tools and prompts with MCP Inspector

Start the Inspector from this directory:

```sh
npx -y @modelcontextprotocol/inspector .venv/bin/python "$PWD/mcp_server.py"
```

If Wikipedia requests fail with `CERTIFICATE_VERIFY_FAILED` in this environment, temporarily disable TLS verification for the Inspector and its MCP server process:

```sh
npx -y @modelcontextprotocol/inspector /usr/bin/env WIKIPEDIA_DISABLE_TLS_VERIFY=1 "$PWD/.venv/bin/python" "$PWD/mcp_server.py"
```

Inspector does not necessarily pass its own environment variables through to the launched server. Using `/usr/bin/env` here sets the variable directly on the MCP server process. This only affects requests to `en.wikipedia.org`. You will see an insecure HTTPS warning while it is enabled. Use it only as a temporary diagnostic; restart the Inspector with the normal command to restore certificate verification.

In the Inspector UI, open **Tools** and call each tool with these sample arguments:

| Tool | Sample arguments |
| --- | --- |
| `fetch_wikipedia_info` | `{"query":"Ada Lovelace"}` |
| `list_wikipedia_sections` | `{"topic":"Ada Lovelace"}` |
| `get_section_content` | `{"topic":"Ada Lovelace","section_title":"Early life"}` |

Open **Prompts**, select `highlight_sections_prompt`, provide `topic` (for example, `Ada Lovelace`), and invoke it. The returned message is the prompt template rendered with your topic; the Inspector does not run that message through an AI model.

The Wikipedia tools require network access. Wikipedia article names and section titles can vary, so if the sample section title is not found, call `list_wikipedia_sections` first and use an exact title from its result.

## Test prompts from Python

With the project environment active, the client helpers can also be called from a short Python script. This checks prompt discovery and prompt rendering without calling OpenAI:

```sh
.venv/bin/python - <<'PY'
import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from mcp_client import invoke_mcp_prompt, list_mcp_prompts


async def main():
	server = StdioServerParameters(
		command=sys.executable,
		args=[str(Path("mcp_server.py").resolve())],
	)
	async with stdio_client(server) as (read, write):
		async with ClientSession(read, write) as session:
			await session.initialize()
			prompts = await list_mcp_prompts(session)
			print("Available prompts:", [prompt.name for prompt in prompts])

			rendered = await invoke_mcp_prompt(
				session,
				"highlight_sections_prompt",
				{"topic": "Ada Lovelace"},
			)
			for message in rendered.messages:
				print(f"{message.role}: {message.content.text}")


asyncio.run(main())
PY
```

## Run the MCP server standalone

The server uses stdio transport and is normally launched by the client or Inspector. To start it directly for an MCP host that is configured to launch a local stdio server:

```sh
.venv/bin/python mcp_server.py
```

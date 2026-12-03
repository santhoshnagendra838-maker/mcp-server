import logging
import os
from uuid import uuid4

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from mcp_client import _format_content
from web_agent import get_agent_runner

logger = logging.getLogger(__name__)


st.set_page_config(
    page_title="Wikipedia AI",
    page_icon="📚",
    layout="centered",
)

st.markdown(
    """
    <style>
      .stApp { background: linear-gradient(180deg, #f7f9ff 0%, #ffffff 360px); }
      [data-testid="stHeader"] { background: transparent; }
      .hero { padding: 1.6rem 0 0.6rem; }
      .hero h1 { letter-spacing: -0.04em; margin-bottom: .35rem; }
      .hero p { color: #64748b; font-size: 1.05rem; }
      [data-testid="stChatMessage"] {
        border: 1px solid #e8edf5; border-radius: 18px;
        padding: .8rem 1rem; background: rgba(255,255,255,.92);
      }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### 📚 Wikipedia AI")
    st.caption("OpenAI chat connected to your local Wikipedia MCP server.")
    st.markdown(f"**Model**  \n`{os.getenv('OPENAI_MODEL', 'gpt-4o-mini')}`")
    if os.getenv("WIKIPEDIA_DISABLE_TLS_VERIFY") == "1":
        st.warning("Wikipedia TLS verification is disabled for this session.")
    if st.button("New conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid4())
        st.rerun()
    st.divider()
    st.caption("Your API key stays in the server environment; it is not shown in this UI.")

st.markdown(
    """
    <div class="hero">
      <h1>Ask Wikipedia</h1>
      <p>Ask a question and the assistant can look it up using your MCP tools.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is not set in the environment running this app.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid4())

if "mcp_prompts" not in st.session_state:
    try:
        st.session_state.mcp_prompts = get_agent_runner().list_prompts()
        st.session_state.mcp_prompt_load_error = None
    except Exception as exc:
        logger.exception("Failed to list MCP prompts")
        st.session_state.mcp_prompts = []
        st.session_state.mcp_prompt_load_error = str(exc)

if "mcp_resources" not in st.session_state:
    try:
        st.session_state.mcp_resources = get_agent_runner().list_resources()
        st.session_state.mcp_resource_load_error = None
    except Exception as exc:
        logger.exception("Failed to list MCP resources")
        st.session_state.mcp_resources = []
        st.session_state.mcp_resource_load_error = str(exc)

with st.expander("Choose a topic from an MCP resource", expanded=True):
    if st.session_state.mcp_resource_load_error:
        st.warning(f"Could not load MCP resources: {st.session_state.mcp_resource_load_error}")
    elif not st.session_state.mcp_resources:
        st.info("The MCP server does not currently advertise any resources.")
    else:
        selected_resource = st.selectbox(
            "Topic resource",
            st.session_state.mcp_resources,
            format_func=lambda item: f"{item.name} ({item.uri})",
            key="topic_resource_selector",
        )
        resource_uri = str(selected_resource.uri)
        if st.session_state.get("loaded_topic_resource_uri") != resource_uri:
            try:
                result = get_agent_runner().read_resource(resource_uri)
                resource_text = "\n".join(
                    getattr(item, "text", str(item)) for item in result.contents
                )
                topics = list(dict.fromkeys(
                    line.strip() for line in resource_text.splitlines() if line.strip()
                ))
                st.session_state.loaded_topic_resource_uri = resource_uri
                st.session_state.resource_topics = topics
                st.session_state.topic_resource_error = None
            except Exception as exc:
                logger.exception("Failed to read topic resource")
                st.session_state.resource_topics = []
                st.session_state.topic_resource_error = str(exc)

        if st.session_state.get("topic_resource_error"):
            st.warning(f"Could not read the selected resource: {st.session_state.topic_resource_error}")
        elif not st.session_state.get("resource_topics"):
            st.info("This resource has no text topics to select.")
        else:
            selected_topic = st.selectbox(
                "Topic",
                st.session_state.resource_topics,
                key="selected_resource_topic",
            )
            search_col, sections_col = st.columns(2)
            if search_col.button("Search Wikipedia", use_container_width=True):
                try:
                    with st.spinner(f"Searching Wikipedia for {selected_topic}…"):
                        result = get_agent_runner().invoke(
                            f"Research {selected_topic}. Give a clear overview and cite the Wikipedia article URL.",
                            st.session_state.thread_id,
                        )
                    st.session_state.messages = result["messages"]
                    st.rerun()
                except Exception as exc:
                    logger.exception("Topic research failed")
                    st.error(f"Wikipedia search failed: {exc}")

            if sections_col.button("List article sections", use_container_width=True):
                try:
                    with st.spinner(f"Loading sections for {selected_topic}…"):
                        sections = get_agent_runner().list_wikipedia_sections(selected_topic)
                    st.session_state.topic_sections = sections
                    st.session_state.topic_sections_name = selected_topic
                except Exception as exc:
                    logger.exception("Failed to list article sections")
                    st.error(f"Could not list sections: {exc}")

            if (
                st.session_state.get("topic_sections_name") == selected_topic
                and st.session_state.get("topic_sections") is not None
            ):
                sections = st.session_state.topic_sections
                if sections:
                    st.markdown(f"**Sections in {selected_topic}:**")
                    st.markdown("\n".join(f"- {section}" for section in sections))
                else:
                    st.info("No sections were returned for this article.")

            if st.session_state.mcp_prompts:
                selected_topic_prompt = st.selectbox(
                    "Research prompt",
                    st.session_state.mcp_prompts,
                    format_func=lambda item: item.name,
                    key="topic_research_prompt",
                )
                if st.button("Read about topic with prompt", use_container_width=True):
                    try:
                        with st.spinner("Running prompt and researching topic…"):
                            result = get_agent_runner().invoke_prompt(
                                selected_topic_prompt.name,
                                {"topic": selected_topic},
                                st.session_state.thread_id,
                            )
                        st.session_state.messages = result["messages"]
                        st.rerun()
                    except Exception as exc:
                        logger.exception("Topic prompt invocation failed")
                        st.error(f"Prompt research failed: {exc}")

with st.expander("Run an MCP prompt", expanded=False):
    if st.session_state.mcp_prompt_load_error:
        st.warning(f"Could not load MCP prompts: {st.session_state.mcp_prompt_load_error}")
    elif not st.session_state.mcp_prompts:
        st.info("The MCP server does not currently advertise any prompts.")
    else:
        selected_prompt = st.selectbox(
            "Prompt",
            st.session_state.mcp_prompts,
            format_func=lambda item: item.name,
        )
        if selected_prompt.description:
            st.caption(selected_prompt.description)

        with st.form("mcp_prompt_form"):
            prompt_arguments = {}
            for argument in selected_prompt.arguments or []:
                prompt_arguments[argument.name] = st.text_input(
                    argument.name,
                    help=argument.description or None,
                )
            run_prompt = st.form_submit_button("Run prompt")

        if run_prompt:
            missing_arguments = [
                argument.name
                for argument in selected_prompt.arguments or []
                if argument.required and not prompt_arguments.get(argument.name, "").strip()
            ]
            if missing_arguments:
                st.error(
                    "Required prompt argument(s): " + ", ".join(missing_arguments)
                )
            else:
                prompt_arguments = {
                    name: value.strip()
                    for name, value in prompt_arguments.items()
                    if value.strip()
                }
                try:
                    with st.spinner("Invoking MCP prompt and researching…"):
                        result = get_agent_runner().invoke_prompt(
                            selected_prompt.name,
                            prompt_arguments,
                            st.session_state.thread_id,
                        )
                    st.session_state.messages = result["messages"]
                    st.rerun()
                except Exception as exc:
                    logger.exception("MCP prompt invocation failed")
                    st.error(f"Prompt request failed: {exc}")

for message in st.session_state.messages:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(_format_content(message.content))
    elif isinstance(message, AIMessage):
        text = _format_content(message.content)
        if text or message.tool_calls:
            with st.chat_message("assistant"):
                if text:
                    st.markdown(text)
                if message.tool_calls:
                    tool_names = ", ".join(call["name"] for call in message.tool_calls)
                    st.caption(f"Using MCP tool: {tool_names}")

prompt = st.chat_input("Ask Wikipedia… about some topic. Just type the topic")
if prompt:
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching and thinking…"):
                result = get_agent_runner().invoke(prompt, st.session_state.thread_id)
            st.session_state.messages = result["messages"]
            answer = next(
                message
                for message in reversed(st.session_state.messages)
                if isinstance(message, AIMessage)
            )
            answer_text = _format_content(answer.content)
            if answer_text:
                st.markdown(answer_text)
            elif answer.tool_calls:
                st.info("The assistant requested a tool but did not return a text answer.")
        except Exception as exc:
            logger.exception("Chat request failed")
            st.error(f"Request failed: {exc}")
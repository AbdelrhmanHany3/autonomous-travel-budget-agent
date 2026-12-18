"""Simple Streamlit Web UI for the Autonomous Travel & Budget Planning Agent."""

import asyncio
from pathlib import Path

import streamlit as st
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import create_react_agent

from agent.travel_agent import (
    MAX_ITERATIONS,
    _ainvoke_with_retry,
    _extract_text,
    _short_preview,
    get_llm,
    load_system_prompt,
)
from rag.retriever import search_travel_knowledge_base

OUTPUT_DIR = Path("outputs")

st.set_page_config(
    page_title="Autonomous Travel & Budget Planner",
    page_icon="✈️",
    layout="wide",
)

st.title("✈️ Autonomous Travel & Budget Planning Agent")
st.caption("LangChain + FastMCP (stdio) + ChromaDB RAG (12 travel policy docs)")

# Keep conversation history and LangGraph memory in Streamlit session state.
if "messages" not in st.session_state:
    st.session_state.messages = []
if "memory" not in st.session_state:
    st.session_state.memory = InMemorySaver()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "streamlit-demo"


async def run_turn_ui(user_query: str):
    """Run one agent turn and return (final_text, trace_steps)."""
    import sys

    mcp_config = {
        "travel": {
            "command": sys.executable,
            "args": ["-m", "mcp_server.server"],
            "transport": "stdio",
        }
    }
    client = MultiServerMCPClient(mcp_config)
    mcp_tools = await client.get_tools()
    all_tools = mcp_tools + [search_travel_knowledge_base]

    agent = create_react_agent(
        model=get_llm(),
        tools=all_tools,
        checkpointer=st.session_state.memory,
    )

    messages = [
        SystemMessage(content=load_system_prompt()),
        HumanMessage(content=user_query),
    ]
    config = {
        "configurable": {"thread_id": st.session_state.thread_id},
        "recursion_limit": MAX_ITERATIONS * 2,
    }

    result = await _ainvoke_with_retry(agent, messages, config)

    # Extract only the steps from the latest user turn.
    last_human_idx = max(
        i for i, m in enumerate(result["messages"]) if m.type == "human"
    )
    new_msgs = result["messages"][last_human_idx + 1 :]

    trace = []
    for msg in new_msgs:
        if getattr(msg, "tool_calls", None):
            for call in msg.tool_calls:
                trace.append(("tool", call["name"], call.get("args", {})))
        elif msg.type == "tool":
            trace.append(("result", msg.name or "tool", _short_preview(_extract_text(msg.content), 220)))

    return _extract_text(result["messages"][-1].content), trace


# Sidebar: info, saved files download, and reset button.
with st.sidebar:
    st.header("System Info")
    st.markdown(
        """
        - **MCP Server:** `travel-mcp-server` (`stdio`)
        - **RAG Store:** ChromaDB (`12` docs, `k=4`)
        - **Max Iterations:** `8`
        - **Safety Gate:** `confirm=True` before saving
        """
    )

    st.divider()
    st.subheader("Saved Itineraries")
    saved_files = sorted(OUTPUT_DIR.glob("*.json")) if OUTPUT_DIR.exists() else []
    if saved_files:
        for f in saved_files:
            st.download_button(
                label=f"Download {f.name}",
                data=f.read_text(encoding="utf-8"),
                file_name=f.name,
                mime="application/json",
                use_container_width=True,
            )
    else:
        st.caption("No itineraries saved yet.")

    st.divider()
    if st.button("New Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.memory = InMemorySaver()
        st.rerun()


# Render previous chat messages cleanly with rendered Markdown.
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("trace"):
            with st.expander(f"Agent Lifecycle & Tool Calls ({len(msg['trace'])} events)"):
                for kind, name, detail in msg["trace"]:
                    if kind == "tool":
                        st.markdown(f"**→ Tool called:** `{name}`")
                        st.json(detail)
                    else:
                        st.caption(f"Observation ({name}): {detail}")
        st.markdown(msg["content"])

# Chat input box.
prompt = st.chat_input("Ask to plan a trip (e.g. 4 days CAI to IST under 1200 USD)...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Planning, checking RAG policies, and calculating budget..."):
            reply, trace = asyncio.run(run_turn_ui(prompt))

        if trace:
            with st.expander(f"Agent Lifecycle & Tool Calls ({len(trace)} events)", expanded=False):
                for kind, name, detail in trace:
                    if kind == "tool":
                        st.markdown(f"**→ Tool called:** `{name}`")
                        st.json(detail)
                    else:
                        st.caption(f"Observation ({name}): {detail}")

        st.markdown(reply)

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "trace": trace}
    )
    st.rerun()
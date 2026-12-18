"""Simple, readable LangChain agent connected to FastMCP and local RAG."""

import os
import sys
import time
from pathlib import Path
from typing import Any, List

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import create_react_agent

from rag.retriever import search_travel_knowledge_base

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
PROMPTS_DIR = ROOT_DIR / "prompts"
MAX_ITERATIONS = 8


def load_system_prompt() -> str:
    """Read external prompt files so instructions are never hard-coded in Python."""
    parts = [
        (PROMPTS_DIR / "system_prompt.txt").read_text(encoding="utf-8"),
        (PROMPTS_DIR / "replan_prompt.txt").read_text(encoding="utf-8"),
        (PROMPTS_DIR / "citation_rules.txt").read_text(encoding="utf-8"),
    ]
    return "\n\n".join(parts)


def get_llm():
    """Return the configured LangChain chat model from environment variables."""
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            temperature=0,
        )
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0,
        )
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3.2"),
            temperature=0,
        )
    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")


def _invoke_with_retry(agent: Any, messages: List[Any], config: dict) -> dict:
    """Retry model calls up to 2 times with backoff on transient API errors."""
    last_error = None
    for attempt in range(3):
        try:
            return agent.invoke({"messages": messages}, config=config)
        except Exception as exc:
            last_error = exc
            if attempt < 2:
                wait = 2 * (attempt + 1)
                print(f"[Lifecycle: Error Recovery] Model call failed ({exc}). Retrying in {wait}s...")
                time.sleep(wait)
    raise RuntimeError(f"Model failed after retries: {last_error}")


async def run_agent_turn(user_query: str, thread_id: str = "demo-session") -> str:
    """Connect to the FastMCP server over stdio and run one autonomous agent turn."""
    print("\n[Lifecycle 1/7: Goal Intake]", user_query)

    mcp_server_config = {
        "travel": {
            "command": sys.executable,
            "args": ["-m", "mcp_server.server"],
            "transport": "stdio",
        }
    }

    async with MultiServerMCPClient(mcp_server_config) as client:
        mcp_tools = await client.get_tools()
        all_tools = mcp_tools + [search_travel_knowledge_base]

        llm = get_llm()
        memory = InMemorySaver()
        system_prompt = load_system_prompt()

        agent = create_react_agent(
            model=llm,
            tools=all_tools,
            checkpointer=memory,
        )

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_query),
        ]
        # LangGraph counts internal steps, so 2 * MAX_ITERATIONS bounds tool loops cleanly.
        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": MAX_ITERATIONS * 2,
        }

        print(f"[Lifecycle 2/7: Planning & Reasoning] Running agent with {len(all_tools)} tools (max_iterations={MAX_ITERATIONS})...")
        result = _invoke_with_retry(agent, messages, config)

        for msg in result["messages"]:
            if getattr(msg, "tool_calls", None):
                for call in msg.tool_calls:
                    print(f"[Lifecycle 3-4/7: Tool Selection & Action] {call['name']}({call['args']})")
            elif msg.type == "tool":
                preview = str(msg.content)[:180].replace("\n", " ")
                print(f"[Lifecycle 5/7: Observation] {preview}...")

        print("[Lifecycle 6/7: State & Memory Update] Conversation saved to InMemorySaver.")
        final_answer = result["messages"][-1].content
        print("[Lifecycle 7/7: Termination] Goal finished.\n")
        return str(final_answer)

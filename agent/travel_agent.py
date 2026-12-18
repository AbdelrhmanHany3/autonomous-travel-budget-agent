"""Simple, readable LangChain agent connected to FastMCP and local RAG."""

import asyncio
import logging
import os
import sys
import warnings
from pathlib import Path
from typing import Any, List

from dotenv import load_dotenv

# Silence noisy third-party warnings so the live demo terminal stays clean.
warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
logging.getLogger("langchain_google_genai").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import create_react_agent

from rag.retriever import search_travel_knowledge_base

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
PROMPTS_DIR = ROOT_DIR / "prompts"
MAX_ITERATIONS = 8

# Keep memory at module level so follow-up turns share conversation state.
_MEMORY = InMemorySaver()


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
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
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


def _extract_text(content: Any) -> str:
    """Convert Gemini content blocks into clean plain text for the terminal."""
    if isinstance(content, list):
        parts = [
            item["text"]
            for item in content
            if isinstance(item, dict) and "text" in item
        ]
        return "\n".join(parts).strip()
    return str(content).strip()


def _short_preview(text: str, limit: int = 120) -> str:
    """Return a clean single-line summary of a tool result."""
    clean = " ".join(text.replace("\n", " ").split())
    return clean if len(clean) <= limit else clean[:limit] + "..."


async def _ainvoke_with_retry(agent: Any, messages: List[Any], config: dict) -> dict:
    """Retry async model calls up to 2 times with backoff on transient API errors."""
    last_error = None
    for attempt in range(3):
        try:
            return await agent.ainvoke({"messages": messages}, config=config)
        except Exception as exc:
            last_error = exc
            if attempt < 2:
                wait = 2 * (attempt + 1)
                print(f"  ! Retrying in {wait}s after error: {exc}")
                await asyncio.sleep(wait)
    raise RuntimeError(f"Model failed after retries: {last_error}")


async def run_agent_turn(user_query: str, thread_id: str = "demo-session") -> str:
    """Connect to the FastMCP server over stdio and run one autonomous agent turn."""
    print("\n" + "=" * 60)
    print(f"[1/7 Goal] {user_query}")

    mcp_server_config = {
        "travel": {
            "command": sys.executable,
            "args": ["-m", "mcp_server.server"],
            "transport": "stdio",
        }
    }

    client = MultiServerMCPClient(mcp_server_config)
    mcp_tools = await client.get_tools()
    all_tools = mcp_tools + [search_travel_knowledge_base]

    llm = get_llm()
    system_prompt = load_system_prompt()

    agent = create_react_agent(
        model=llm,
        tools=all_tools,
        checkpointer=_MEMORY,
    )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_query),
    ]
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": MAX_ITERATIONS * 2,
    }

    print(f"[2/7 Plan] Running agent ({len(all_tools)} tools, max_iterations={MAX_ITERATIONS})")
    result = await _ainvoke_with_retry(agent, messages, config)

    # Print only the new messages generated in this turn (clean lifecycle trace).
    print("[3-5/7 Actions & Observations]")
    for msg in result["messages"]:
        if getattr(msg, "tool_calls", None):
            for call in msg.tool_calls:
                print(f"  -> Tool: {call['name']}")
        elif msg.type == "tool":
            print(f"     Result: {_short_preview(_extract_text(msg.content))}")

    print("[6/7 Memory] Saved to InMemorySaver")
    print("[7/7 Done] Response ready")
    print("=" * 60 + "\n")

    return _extract_text(result["messages"][-1].content)
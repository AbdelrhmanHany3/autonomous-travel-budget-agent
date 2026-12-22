"""Simple, readable LangChain agent connected to FastMCP and local RAG."""

import asyncio
import inspect
import logging
import os
import sys
import warnings
from pathlib import Path
from typing import Any, List, Tuple

from dotenv import load_dotenv

# Silence noisy third-party warnings so the live demo terminal stays clean.
warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
logging.getLogger("langchain_google_genai").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import create_react_agent

from rag.retriever import search_travel_knowledge_base

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
PROMPTS_DIR = ROOT_DIR / "prompts"
MAX_ITERATIONS = 8
BUDGET_RESOURCE_URI = "travel://budget-guidelines"

# Keep memory at module level so follow-up CLI turns share conversation state.
_MEMORY = InMemorySaver()


def get_mcp_server_config() -> dict:
    """Return the stdio FastMCP server configuration."""
    return {
        "travel": {
            "command": sys.executable,
            "args": ["-m", "mcp_server.server"],
            "transport": "stdio",
        }
    }


def load_system_prompt(budget_guidelines_text: str = "") -> str:
    """Read external prompt files and attach the MCP budget-guidelines resource."""
    parts = [
        (PROMPTS_DIR / "system_prompt.txt").read_text(encoding="utf-8"),
        (PROMPTS_DIR / "replan_prompt.txt").read_text(encoding="utf-8"),
        (PROMPTS_DIR / "citation_rules.txt").read_text(encoding="utf-8"),
    ]
    if budget_guidelines_text.strip():
        parts.append(
            f"MCP Resource ({BUDGET_RESOURCE_URI}) - Daily food & transit guidelines (USD):\n"
            f"{budget_guidelines_text.strip()}"
        )
    return "\n\n".join(parts)


async def load_mcp_budget_guidelines(client: MultiServerMCPClient) -> str:
    """Fetch the read-only travel://budget-guidelines resource from the MCP server."""
    try:
        blobs = await client.get_resources("travel", uris=[BUDGET_RESOURCE_URI])
        texts: List[str] = []
        for blob in blobs:
            if hasattr(blob, "as_string"):
                texts.append(blob.as_string())
            elif hasattr(blob, "data"):
                data = blob.data
                texts.append(data.decode("utf-8") if isinstance(data, bytes) else str(data))
        return "\n".join(texts).strip()
    except Exception:
        return ""


def get_llm():
    """Return the configured LangChain chat model from environment variables."""
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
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


def _build_react_agent(llm: Any, tools: List[Any], system_prompt: str, checkpointer: Any):
    """Create a LangGraph ReAct agent with system prompt applied once per state."""
    params = inspect.signature(create_react_agent).parameters
    kwargs: dict = {
        "model": llm,
        "tools": tools,
        "checkpointer": checkpointer,
    }
    if "prompt" in params:
        kwargs["prompt"] = system_prompt
    elif "state_modifier" in params:
        kwargs["state_modifier"] = system_prompt
    return create_react_agent(**kwargs)


def _extract_text(content: Any) -> str:
    """Convert Gemini content blocks into clean plain text."""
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


def _latest_turn_messages(all_messages: List[Any]) -> List[Any]:
    """Slice only the messages generated after the latest user input."""
    human_indices = [i for i, m in enumerate(all_messages) if m.type == "human"]
    if not human_indices:
        return all_messages
    return all_messages[human_indices[-1] + 1 :]


async def execute_agent_turn(
    user_query: str,
    thread_id: str = "demo-session",
    checkpointer: Any = None,
) -> Tuple[str, List[Any], int]:
    """Connect to FastMCP over stdio, run one turn, and return (reply, new_messages, tool_count)."""
    client = MultiServerMCPClient(get_mcp_server_config())
    mcp_tools = await client.get_tools()
    budget_guidelines = await load_mcp_budget_guidelines(client)
    all_tools = mcp_tools + [search_travel_knowledge_base]

    llm = get_llm()
    system_prompt = load_system_prompt(budget_guidelines)
    memory = checkpointer if checkpointer is not None else _MEMORY

    agent = _build_react_agent(
        llm=llm,
        tools=all_tools,
        system_prompt=system_prompt,
        checkpointer=memory,
    )

    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": MAX_ITERATIONS * 2,
    }
    result = await _ainvoke_with_retry(agent, [HumanMessage(content=user_query)], config)
    new_msgs = _latest_turn_messages(result["messages"])
    reply = _extract_text(result["messages"][-1].content)
    return reply, new_msgs, len(all_tools)


async def run_agent_turn(user_query: str, thread_id: str = "demo-session") -> str:
    """Run one autonomous agent turn and print the 7-stage lifecycle trace in the CLI."""
    print("\n" + "=" * 60)
    print(f"[1/7 Goal] {user_query}")
    print(f"[2/7 Plan] Connecting to FastMCP & RAG (max_iterations={MAX_ITERATIONS})")

    reply, new_msgs, tool_count = await execute_agent_turn(
        user_query=user_query,
        thread_id=thread_id,
        checkpointer=_MEMORY,
    )

    print(f"[3-5/7 Actions & Observations] ({tool_count} tools available)")
    for msg in new_msgs:
        if getattr(msg, "tool_calls", None):
            for call in msg.tool_calls:
                print(f"  -> Tool: {call['name']}")
        elif msg.type == "tool":
            print(f"     Result: {_short_preview(_extract_text(msg.content))}")

    print("[6/7 Memory] Saved to InMemorySaver")
    print("[7/7 Done] Response ready")
    print("=" * 60 + "\n")

    return reply
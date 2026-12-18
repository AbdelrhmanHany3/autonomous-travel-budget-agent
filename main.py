"""CLI entry point for the Autonomous Travel & Budget Planning Agent."""

import asyncio
from agent.travel_agent import run_agent_turn


async def main() -> None:
    print("=== Autonomous Travel & Budget Planning Agent ===")
    print("Type 'exit' to quit.\n")
    thread_id = "demo-session"

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        try:
            reply = await run_agent_turn(user_input, thread_id=thread_id)
            print(f"Agent:\n{reply}\n")
        except Exception as exc:
            print(f"[Clean Exit Error] {exc}\n")


if __name__ == "__main__":
    asyncio.run(main())

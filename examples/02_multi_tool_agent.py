"""Example 02: Multi-Tool Agent with Concurrent Execution.

Demonstrates an agent with multiple tools. When the LLM requests
multiple tool calls in a single response, AgentVault executes
them concurrently via asyncio.gather — no sequential bottleneck.

Usage:
    python examples/02_multi_tool_agent.py
"""

import asyncio
import json

from agentvault import Agent, tool


@tool
def search_web(query: str) -> str:
    """Search the web for information on a topic."""
    # Simulated search results
    return json.dumps({
        "results": [
            {"title": f"Top result for '{query}'", "snippet": f"Comprehensive overview of {query}..."},
            {"title": f"{query} - Wikipedia", "snippet": f"Wikipedia article about {query}..."},
        ]
    })


@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression safely."""
    allowed_chars = set("0123456789+-*/.() ")
    if not all(c in allowed_chars for c in expression):
        return "Error: Only basic arithmetic expressions are allowed."
    try:
        result = eval(expression)  # Safe because we validated the input
        return str(result)
    except Exception as e:
        return f"Error: {e}"


@tool
def get_date() -> str:
    """Get the current date and time."""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


async def main() -> None:
    agent = Agent(
        name="research_calculator",
        model="gpt-4o-mini",
        system_prompt=(
            "You are a research assistant with access to web search, "
            "a calculator, and a clock. Use multiple tools simultaneously "
            "when it makes sense — they will be executed concurrently."
        ),
        tools=[search_web, calculate, get_date],
    )

    # This prompt should trigger multiple concurrent tool calls
    result = await agent.run(
        "What is 2^10 * 3.14? Also, search for 'asyncio best practices' "
        "and tell me the current date."
    )
    print("\n--- Agent Response ---")
    print(result)


if __name__ == "__main__":
    asyncio.run(main())

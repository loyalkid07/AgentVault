"""Example 04: Multi-Agent Orchestration.

Demonstrates the Orchestrator pattern where a coordinator agent
delegates tasks to specialized sub-agents. Each sub-agent appears
as a tool to the coordinator LLM.

Usage:
    python examples/04_multi_agent.py
"""

import asyncio

from agentvault import Agent, Orchestrator, tool


@tool
def fetch_arxiv_papers(topic: str) -> str:
    """Fetch recent papers from arXiv on a given topic."""
    # Simulated arXiv results
    return (
        f"Recent papers on '{topic}':\n"
        f"1. 'Advances in {topic}' - Published 2026-06-01, 42 citations\n"
        f"2. 'A Survey of {topic} Methods' - Published 2026-05-15, 128 citations\n"
        f"3. '{topic}: Challenges and Opportunities' - Published 2026-04-20, 67 citations"
    )


@tool
def check_grammar(text: str) -> str:
    """Check text for grammatical errors."""
    # Simulated grammar check
    word_count = len(text.split())
    return f"Grammar check passed. Word count: {word_count}. No issues found."


async def main() -> None:
    # -- Sub-agent 1: Researcher --
    researcher = Agent(
        name="researcher",
        model="gpt-4o-mini",
        system_prompt=(
            "You are a deep research specialist. When given a topic, "
            "use available tools to find relevant papers, then provide "
            "a concise summary of the key findings and trends."
        ),
        tools=[fetch_arxiv_papers],
    )

    # -- Sub-agent 2: Writer --
    writer = Agent(
        name="writer",
        model="gpt-4o-mini",
        system_prompt=(
            "You are a technical writer. You take research summaries and "
            "transform them into clear, engaging blog-style content. "
            "Use the grammar checker before finalizing."
        ),
        tools=[check_grammar],
    )

    # -- Coordinator --
    orchestrator = Orchestrator(
        name="content_director",
        model="gpt-4o-mini",
        system_prompt=(
            "You are a content director. Your job is to coordinate the "
            "research and writing process:\n"
            "1. First, delegate research to the 'researcher' agent.\n"
            "2. Then, delegate writing to the 'writer' agent with the research.\n"
            "3. Finally, synthesize and present the finished content."
        ),
        agents=[researcher, writer],
        max_iterations=15,
    )

    result = await orchestrator.run(
        "Create a short blog section about recent advances in "
        "Retrieval-Augmented Generation (RAG)"
    )

    print("\n--- Orchestrator Output ---")
    print(result)


if __name__ == "__main__":
    asyncio.run(main())

# AgentVault

A lightweight, stateless-by-design Python library for creating LLM-powered agents.

## Install

```bash
pip install agentvault                    # Core only
pip install agentvault[redis]             # + Redis state store
pip install agentvault[ray]               # + Ray executor
pip install agentvault[redis,ray,otel]    # Everything
```

## Quick Start

```python
from agentvault import Agent, tool

@tool
def search(query: str) -> str:
    """Search the web for information."""
    return f"Results for: {query}"

agent = Agent(
    name="researcher",
    model="gpt-4o",
    system_prompt="You are a research assistant.",
    tools=[search],
)

# Async
result = await agent.run("Find recent papers on RAG")

# Sync (scripts & notebooks)
result = agent.run_sync("Find recent papers on RAG")
```

## Features

- **Stateless by design** — Session state is externalized to a pluggable `StateStore`. No shared-actor race conditions.
- **Concurrent tool execution** — Multiple tool calls run in parallel via `asyncio.gather`.
- **`@tool` decorator** — Auto-generates OpenAI function-calling schemas from type hints and docstrings.
- **Pluggable backends** — Swap `InMemoryStore` for `RedisStore`, or `AsyncLocalExecutor` for `RayExecutor`, without touching your agent code.
- **Verification loops** — Optional `verifier` callback catches bad LLM outputs before they reach the user.
- **Structured outputs** — Pass a Pydantic model as `output_schema` to guarantee typed responses.
- **Multi-agent orchestration** — `Orchestrator` delegates sub-tasks to specialized agents using the agent-as-tool pattern.
- **Structured logging** — Every LLM call, tool execution, and state transition emits JSON logs. Optional OpenTelemetry spans.

## Production Usage (Redis + Ray)

```python
from agentvault import Agent, tool, RedisStore, RayExecutor

@tool
def query_db(sql: str) -> str:
    """Run a SQL query against the database."""
    return db.execute(sql)

agent = Agent(
    name="analyst",
    model="gpt-4o",
    system_prompt="You are a data analyst.",
    tools=[query_db],
    state_store=RedisStore(url="redis://localhost:6379", ttl=3600),
    executor=RayExecutor(num_replicas=4),
)
```

## Multi-Agent

```python
from agentvault import Agent, Orchestrator

researcher = Agent(name="researcher", model="gpt-4o", system_prompt="You research topics deeply.")
writer = Agent(name="writer", model="gpt-4o", system_prompt="You write clear, engaging content.")

orchestrator = Orchestrator(
    name="coordinator",
    model="gpt-4o",
    system_prompt="You coordinate research and writing. Delegate appropriately.",
    agents=[researcher, writer],
)

result = await orchestrator.run("Write a blog post about async Python")
```

## Structured Output

```python
from pydantic import BaseModel
from agentvault import Agent

class Summary(BaseModel):
    title: str
    key_points: list[str]
    word_count: int

agent = Agent(
    name="summarizer",
    model="gpt-4o",
    system_prompt="You summarize documents into structured JSON.",
    output_schema=Summary,
)

result = await agent.run("Summarize the history of Python")
# result is a Summary instance, not a string
print(result.title)
print(result.key_points)
```

## Verification

```python
from agentvault import Agent, VerifierResult

async def no_pii(response: str) -> VerifierResult:
    """Reject responses containing PII."""
    import re
    if re.search(r'\b\d{3}-\d{2}-\d{4}\b', response):
        return VerifierResult(passed=False, feedback="Remove all PII from your response.")
    return VerifierResult(passed=True)

agent = Agent(
    name="safe_agent",
    model="gpt-4o",
    system_prompt="You are a helpful assistant.",
    verifier=no_pii,
    max_retries=3,
)
```



## Tool Concurrency

By default, if the LLM generates multiple tool calls in a single response, AgentVault executes them concurrently using `asyncio.gather`. This massively speeds up tasks like fetching multiple URLs or database records at once.

If your tools have strict sequential dependencies (e.g., Tool A must create a file before Tool B reads it), you do not need to change any framework code. You simply instruct the LLM in the system prompt: `To run tools with sequential dependencies, execute the first tool, wait for the observation, and then execute the next tool in the subsequent turn.` The LLM natively controls parallel vs. sequential execution simply by how it groups its tool calls.


# AgentVault

A lightweight, stateless-by-design Python library for creating LLM-powered agents.

## Install

```bash
pip install agentvault                    # Core only
pip install agentvault[redis]             # + Redis state store
pip install agentvault[ray]               # + Ray Serve deployment support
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

- **Externalized state** — Session state lives in a pluggable `StateStore`; Redis writes use optimistic revisions to reject stale updates.
- **Concurrent tool execution** — Multiple tool calls run in parallel via `asyncio.gather`.
- **`@tool` decorator** — Auto-generates OpenAI function-calling schemas from type hints and docstrings.
- **Pluggable state** — Use `InMemoryStore` locally and `RedisStore` for shared production sessions.
- **Verification loops** — Optional `verifier` callback catches bad LLM outputs before they reach the user.
- **Structured outputs** — Pass a Pydantic model as `output_schema` for schema-guided generation, validation, and retries.
- **Multi-agent orchestration** — `Orchestrator` delegates sub-tasks to specialized agents using the agent-as-tool pattern.
- **Structured logging** — Every LLM call, tool execution, and state transition emits JSON logs. Optional OpenTelemetry spans.

## Production Usage (Redis + Ray Serve)

```python
import os
import secrets

from ray import serve
from agentvault import AgentDeployment, tool

@tool
def query_db(sql: str) -> str:
    """Run a SQL query against the database."""
    return db.execute(sql)

class AnalystDeployment(AgentDeployment):
    # This hook runs inside each Ray replica. Tool objects and their clients
    # are created on the worker instead of being serialized from the driver.
    def setup_tools(self):
        return [query_db]

    async def authorize_request(self, request, session_id, metadata):
        # Keep real authentication at your gateway or implement this small hook.
        supplied = request.headers.get("authorization", "").removeprefix("Bearer ")
        return secrets.compare_digest(supplied, os.environ["AGENTVAULT_API_TOKEN"])

Analyst = AnalystDeployment.deployment(
    num_replicas=4,
    ray_actor_options={"num_cpus": 0.5},
)

app = Analyst.bind(
    redis_url="redis://localhost:6379/0",
    model="gpt-4o",
    system_prompt="You are a data analyst.",
    state_key_prefix="agentvault:analyst:session:",
)

serve.run(app, route_prefix="/analyst")
```

`POST /analyst` returns JSON. `POST /analyst/stream` returns Server-Sent Events. Both accept:

```json
{
  "session_id": "conversation-123",
  "input_text": "Summarize this quarter",
  "metadata": {}
}
```

Invalid requests return a structured 422 response, stale Redis revisions return 409, and
stream errors use stable `code`, `message`, `retryable`, and `request_id` fields. The default
`authorize_request()` hook allows requests, so production deployments must use an
authentication proxy or override the hook. Use a tenant-specific `state_key_prefix` after
authentication; never trust a caller-supplied tenant ID as authorization.

Conversation history sent to the model is bounded to 50 messages by default while the full
session remains persisted. Set `max_history_messages=None` only when another context policy is
already enforced.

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

## Development checks

```bash
pip install -e ".[dev]"
python -m pytest -q
python -m ruff check src tests
python -m mypy src tests
```



## Tool Concurrency

By default, if the LLM generates multiple tool calls in a single response, AgentVault executes them concurrently using `asyncio.gather`. This massively speeds up tasks like fetching multiple URLs or database records at once.

If your tools have strict sequential dependencies (e.g., Tool A must create a file before Tool B reads it), you do not need to change any framework code. You simply instruct the LLM in the system prompt: `To run tools with sequential dependencies, execute the first tool, wait for the observation, and then execute the next tool in the subsequent turn.` The LLM natively controls parallel vs. sequential execution simply by how it groups its tool calls.


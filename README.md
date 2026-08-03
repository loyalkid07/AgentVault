# AgentVault

AgentVault is an async-first Python runtime for building tool-using LLM agents whose
session state lives outside the agent process. The same core reasoning loop runs locally
or inside persistent Ray Serve replicas, while Redis can provide durable, revision-safe
sessions and each replica owns its tools and client connections.

> **Project status: alpha.** The core loop, state stores, tool system, orchestration,
> MCP client, and Ray Serve deployment are implemented and covered by focused mocked
> tests. Live Ray Serve, Redis, model-provider, and MCP interoperability validation is
> still pending. AgentVault should not yet be treated as production-ready.

## Why AgentVault exists

AgentVault grew out of two failure modes seen in real agent systems:

1. Session state was kept in a shared in-process dictionary. Concurrent async requests
   could interleave and expose one session's context to another request.
2. A Ray orchestration layer captured an initialized agent inside task closures. Model
   configuration, tools, and runtime objects were repeatedly serialized across worker
   boundaries, making orchestration itself a bottleneck and failing on live connections.

Both failures had the same root cause: a process owned state or resources that should not
have been shared or transported.

AgentVault separates those responsibilities:

- **Session state is externalized.** An agent loads a session from a `StateStore` and
  checkpoints it during execution. Redis revisions reject stale same-session writes
  instead of silently replacing newer history.
- **Runtime resources stay on the worker.** A Ray Serve replica constructs and reuses its
  own LLM client, Redis connection, tools, and MCP providers. Requests cross the boundary
  as JSON data; initialized agent objects and live connections do not.
- **The execution model stays small.** The core is an ordinary asynchronous
  reason-act-observe loop, not a graph DSL or a distributed scheduler.

## Architecture

Local development uses an in-memory state store and the local async executor:

```text
User input
   -> Agent
      -> load Session from StateStore
      -> LLM reasoning
      -> concurrent tool execution
      -> checkpoint Session
      -> validate or verify final output
```

Distributed deployment keeps the complete loop on a persistent Ray Serve replica:

```text
HTTP JSON request
   -> Ray Serve replica
      -> worker-owned LLM client
      -> worker-owned ToolRegistry and MCP providers
      -> Redis-backed Session
      -> complete reasoning and tool loop
   -> JSON response or SSE events
```

The Redis session survives replica replacement. Worker-local clients and tools are reused
across requests handled by that replica, but no shared session state is retained inside it.

## What is implemented

- **Async agent loop** with bounded iterations, timeouts, retries, and cancellation.
- **Multiple model providers** through LiteLLM response normalization.
- **Typed tools** using `@tool` to derive JSON schemas from Python annotations.
- **Concurrent tool execution** when a model emits independent calls in one turn.
- **Pluggable session state** through `InMemoryStore`, `RedisStore`, and the `StateStore`
  interface.
- **Optimistic Redis revisions** to expose stale concurrent writes as explicit conflicts.
- **Structured output** using Pydantic schemas, validation feedback, and retry.
- **Optional verification** before a final result reaches the caller.
- **Agent-as-tool orchestration** for sequential or parallel delegation.
- **MCP tool providers** with JSON-response Streamable HTTP lifecycle support.
- **Ray Serve deployment** with worker-local resources, JSON responses, and SSE events.
- **Structured logging and optional OpenTelemetry spans.**
- **Voice-oriented text adapters** for sentence chunking and filler phrases. AgentVault is
  not an audio or realtime voice stack.

## Installation

AgentVault requires Python 3.11 or newer. For the current alpha, install it from the
repository:

```bash
git clone https://github.com/loyalkid07/AgentVault.git
cd AgentVault

# Core runtime
pip install -e .

# Optional Redis, Ray Serve, and OpenTelemetry integrations
pip install -e ".[redis,ray,otel]"
```

Set the API key expected by the model provider selected through LiteLLM. For example:

```bash
export OPENAI_API_KEY="..."
```

In PowerShell:

```powershell
$env:OPENAI_API_KEY = "..."
```

## Quick start

```python
from agentvault import Agent, tool


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"Weather data for {city}"


agent = Agent(
    name="weather-assistant",
    model="gpt-4o-mini",
    system_prompt="Use the weather tool when a user asks about a city.",
    tools=[get_weather],
)

# Use await agent.run(...) inside an async application.
result = agent.run_sync("What is the weather in Bengaluru?")
print(result)
```

Pass a stable `session_id` to continue a conversation through the configured state store:

```python
first = await agent.run("Remember that my destination is Kochi.", session_id="trip-42")
second = await agent.run("What destination did I choose?", session_id="trip-42")
```

Without a `session_id`, AgentVault creates a new ID for that run.

## Redis-backed sessions

`InMemoryStore` is the local default. Use `RedisStore` when sessions must survive process
replacement or be shared safely across application instances:

```python
from agentvault import Agent, RedisStore


store = RedisStore(
    url="redis://localhost:6379/0",
    ttl=3600,
    key_prefix="agentvault:demo:session:",
)

agent = Agent(
    name="assistant",
    model="gpt-4o-mini",
    system_prompt="You are a concise assistant.",
    state_store=store,
)

result = await agent.run("Remember this conversation.", session_id="conversation-123")

# Close application-owned resources during shutdown.
await store.close()
```

Redis stores canonical JSON session records. Each save uses an expected revision. Two
requests may still target the same session concurrently, but a stale request receives a
`StateConflictError` instead of silently overwriting the newer session.

## Distributed deployment with Ray Serve

`AgentDeployment` runs the complete LLM and tool loop inside each Ray Serve replica. Define
tools in `setup_tools()` so they are constructed on the replica instead of passed from the
driver:

```python
import os
import secrets

from ray import serve

from agentvault import AgentDeployment, tool


class AnalystDeployment(AgentDeployment):
    def setup_tools(self):
        # This hook runs while the Ray replica is being initialized.
        metric_catalog = {
            "revenue": "Revenue increased 12% quarter over quarter.",
            "retention": "Customer retention is 94%.",
        }

        @tool
        def lookup_metric(name: str) -> str:
            """Look up a business metric by name."""
            return metric_catalog.get(name.lower(), f"Unknown metric: {name}")

        return [lookup_metric]

    async def authorize_request(self, request, session_id, metadata):
        supplied = request.headers.get("authorization", "").removeprefix("Bearer ")
        expected = os.environ["AGENTVAULT_API_TOKEN"]
        return secrets.compare_digest(supplied, expected)


Analyst = AnalystDeployment.deployment(
    num_replicas=4,
    ray_actor_options={"num_cpus": 0.5},
)

app = Analyst.bind(
    redis_url="redis://localhost:6379/0",
    model="gpt-4o-mini",
    system_prompt="You are a data analyst. Use tools for requested metrics.",
    state_key_prefix="agentvault:analyst:session:",
)

serve.run(app, route_prefix="/analyst")
```

`POST /analyst` returns JSON. `POST /analyst/stream` returns Server-Sent Events. Both accept:

```json
{
  "session_id": "conversation-123",
  "input_text": "Summarize revenue",
  "metadata": {}
}
```

Invalid requests return a structured `422` response and stale Redis revisions return `409`.
Stream errors include stable `code`, `message`, `retryable`, and `request_id` fields.

The default `authorize_request()` implementation allows requests. A real deployment must
use an authenticated gateway or override the hook. Use an authenticated, tenant-specific
`state_key_prefix`; never treat a caller-supplied tenant ID as authorization.

## MCP tools

External MCP tools implement the same `ToolProvider` boundary as local tools. For Ray Serve,
construct the provider on the worker:

```python
import os

from agentvault import AgentDeployment, MCPToolProvider


class ResearchDeployment(AgentDeployment):
    def setup_tool_providers(self):
        return [
            MCPToolProvider(
                "http://mcp-server:8080",
                headers={"Authorization": f"Bearer {os.environ['MCP_TOKEN']}"},
            )
        ]
```

The current client supports initialization, session IDs, paginated tool discovery, tool
calls, structured JSON results, protocol error handling, and clean shutdown. Full MCP
transport coverage, OAuth flows, notifications, progress, cancellation, and live server
interoperability remain future work.

## Structured output

Pass a Pydantic model as `output_schema`. AgentVault guides the model with the schema,
parses the response, and can retry with validation feedback:

```python
from pydantic import BaseModel

from agentvault import Agent


class Summary(BaseModel):
    title: str
    key_points: list[str]


agent = Agent(
    name="summarizer",
    model="gpt-4o-mini",
    system_prompt="Summarize the requested topic.",
    output_schema=Summary,
)

result = await agent.run("Summarize why idempotency matters.")
print(result.title)
```

## Output verification

An optional verifier can reject a generated response and provide feedback for another
attempt:

```python
from agentvault import Agent, VerifierResult


async def require_source(response: str) -> VerifierResult:
    if "Source:" not in response:
        return VerifierResult(passed=False, feedback="Include a Source section.")
    return VerifierResult(passed=True)


agent = Agent(
    name="researcher",
    model="gpt-4o-mini",
    system_prompt="Answer using the supplied research tools.",
    verifier=require_source,
    max_retries=2,
)
```

A verifier is an application callback, not a complete security or factuality guarantee.

## Multi-agent orchestration

`Orchestrator` exposes specialized agents to a coordinator as tools. It reuses the normal
tool-calling path rather than introducing a separate workflow engine:

```python
from agentvault import Agent, Orchestrator


researcher = Agent(
    name="researcher",
    model="gpt-4o-mini",
    system_prompt="Research the requested subject.",
)

writer = Agent(
    name="writer",
    model="gpt-4o-mini",
    system_prompt="Turn supplied research into clear prose.",
)

orchestrator = Orchestrator(
    name="coordinator",
    model="gpt-4o-mini",
    system_prompt="Delegate research and writing to the appropriate agents.",
    agents=[researcher, writer],
)

result = await orchestrator.run("Explain optimistic concurrency in Redis.")
```

## Context and concurrency behavior

Conversation history sent to the model is bounded to 50 messages by default, while the full
session remains persisted. The bound is message-based, not token-aware. Set
`max_history_messages=None` only when the application enforces another context policy.

When a model emits multiple tool calls in one response, AgentVault executes them concurrently.
This can reduce latency for independent operations. Tools with ordering dependencies should be
issued in separate reasoning turns; prompting can encourage that behavior, but it is not a hard
workflow guarantee.

## Current limitations

AgentVault deliberately does not yet claim:

- live-verified production operation across Ray Serve, Redis, LiteLLM providers, and MCP;
- durable mid-run resume after process failure;
- human approval or deferred execution for sensitive tools;
- token-aware context compaction, model routing, prompt caching, or cost budgets;
- full MCP Streamable HTTP coverage;
- a workflow graph engine, hosted observability UI, or realtime audio runtime;
- automatic authentication or tenant isolation without application configuration.

The immediate engineering priority is live integration and packaging evidence. Durable run
checkpoints, lifecycle policy hooks, trajectory evaluations, usage limits, and approval flows
come after the current boundaries are proven.

## Examples

The [`examples`](examples/) directory contains runnable demonstrations:

| Example | Demonstrates |
|---|---|
| [`01_simple_agent.py`](examples/01_simple_agent.py) | A local agent with one tool |
| [`02_multi_tool_agent.py`](examples/02_multi_tool_agent.py) | Multiple tools and concurrent execution |
| [`03_structured_output.py`](examples/03_structured_output.py) | Pydantic-validated output |
| [`04_multi_agent.py`](examples/04_multi_agent.py) | Agent-as-tool orchestration |

## Development

```bash
pip install -e ".[dev]"
python -m pytest -q
python -m ruff check src tests
python -m mypy src tests
```

CI runs the package checks defined in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Design principles

- **Externalize session state.** Do not make a worker process the source of truth for a
  conversation.
- **Keep resources where they are used.** Construct tools and clients on the worker that
  executes them.
- **Prefer explicit conflicts to silent corruption.** Concurrent updates must be visible.
- **Use pluggable interfaces, not deep inheritance.** State stores, executors, and tool
  providers have narrow responsibilities.
- **Choose boring engineering.** Add an abstraction only when it solves a demonstrated
  boundary or failure mode.

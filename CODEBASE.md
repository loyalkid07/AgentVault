# AgentVault — Full Codebase Walkthrough

> **What this document is:** A complete, engineering-level walkthrough of every
> module in AgentVault. For each file: what it does, every design decision made,
> the reasoning behind it, and the tradeoffs that were accepted. Written for a
> developer who will extend or operate this system.

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Package Layout](#2-package-layout)
3. [`_types.py` — Shared Type Definitions](#3-_typespy--shared-type-definitions)
4. [`errors.py` — Exception Hierarchy](#4-errorspy--exception-hierarchy)
5. [`config.py` — Validated Agent Configuration](#5-configpy--validated-agent-configuration)
6. [`logging.py` — Structured Logging + OTel](#6-loggingpy--structured-logging--otel)
7. [`tools/decorator.py` — `@tool` Decorator](#7-toolsdecoratorpy--tool-decorator)
8. [`tools/registry.py` — Tool Registry and Dispatch](#8-toolsregistrypy--tool-registry-and-dispatch)
9. [`tools/mcp_client.py` — MCP Tool Provider](#9-toolsmcp_clientpy--mcp-tool-provider)
10. [`state/base.py` — StateStore ABC](#10-statebasepy--statestore-abc)
11. [`state/memory.py` — InMemoryStore](#11-statememorypy--inmemorystore)
12. [`state/redis.py` — RedisStore](#12-stateredisspy--redisstore)
13. [`llm/client.py` — LLM Client](#13-llmclientpy--llm-client)
14. [`executors/base.py` — Executor ABC](#14-executorsbasepy--executor-abc)
15. [`executors/local.py` — AsyncLocalExecutor](#15-executorslocalpy--asynclocalexecutor)
16. [`_loop.py` — Core Reason → Act → Observe Loop](#16-_looppy--core-reason--act--observe-loop)
17. [`agent.py` — The Agent Class](#17-agentpy--the-agent-class)
18. [`orchestrator.py` — Multi-Agent Orchestration](#18-orchestratorpy--multi-agent-orchestration)
19. [`serve.py` — Ray Serve Distributed Deployment](#19-servepy--ray-serve-distributed-deployment)
20. [`voice.py` — TTS Voice Pipeline Utility](#20-voicepy--tts-voice-pipeline-utility)
21. [`__init__.py` — Public API Surface](#21-__init__py--public-api-surface)
22. [How the Pieces Fit Together](#22-how-the-pieces-fit-together)
23. [What to Watch in Production](#23-what-to-watch-in-production)
24. [Known Gaps and Deferred Work](#24-known-gaps-and-deferred-work)

---

## 1. Architecture Overview

AgentVault is an agent harness — not an agent. It provides the scaffolding
that turns an LLM + tools + state into a production-grade agent loop.

The core design philosophy is **boring over clever**. Every component does
one thing, has one external seam, and is replaceable independently. There are
no "agent graphs", no DSLs, no decorators-that-configure-magic — just Python
functions wired together explicitly.

### The Two Execution Paths

```
                    ┌──────────────────────────────────────────┐
                    │           Developer writes:              │
                    │   Agent(..., tools=[fn1, fn2])           │
                    │   await agent.run("question")            │
                    └──────────────────┬───────────────────────┘
                                       │
                    ┌──────────────────▼───────────────────────┐
                    │              Path A: Local                │
                    │     Agent → AsyncLocalExecutor           │
                    │       → run_agent_loop(...)              │
                    │     (single process, async, in-process)  │
                    └──────────────────────────────────────────┘

                    ┌──────────────────────────────────────────┐
                    │           Developer writes:              │
                    │   class MyAgent(AgentDeployment): ...    │
                    │   serve.run(MyAgent.bind(...))           │
                    └──────────────────┬───────────────────────┘
                                       │
                    ┌──────────────────▼───────────────────────┐
                    │           Path B: Distributed            │
                    │   AgentDeployment → Ray Actor            │
                    │     (persistent, multi-replica,          │
                    │      load-balanced, hot connections)      │
                    └──────────────────────────────────────────┘
```

Both paths use the same `run_agent_loop` free function under the hood. The
distributed path calls it directly inside the Ray Actor rather than through
an Executor.

### The Reason → Act → Observe Loop

Every agent turn follows the same pattern:

```
User input → Session load → LLM call
                                │
                   ┌────────────▼───────────┐
                   │   Did LLM call tools?  │
                   │  Yes → Execute tools   │
                   │     → Append results   │
                   │     → Save session     │
                   │     → Loop again       │
                   │  No → Text response    │
                   │     → Verify? (opt)    │
                   │     → Parse? (opt)     │
                   │     → Save session     │
                   │     → Return           │
                   └────────────────────────┘
```

This is the ReAct pattern (Reason → Act → Observe), implemented as a simple
`for` loop with no graph abstractions.

---

## 2. Package Layout

```
src/agentvault/
├── __init__.py          # Public API surface — everything re-exported here
├── _types.py            # Shared dataclasses — no external deps, no circular imports
├── _loop.py             # Free function: the core Reason-Act-Observe loop
├── agent.py             # Agent class — glues config, executor, loop, tools, state
├── config.py            # AgentConfig — Pydantic-validated, frozen config struct
├── errors.py            # Exception hierarchy — all errors inherit AgentVaultError
├── logging.py           # Structured JSON logging + optional OTel spans
├── orchestrator.py      # Multi-agent coordination (agent-as-tool pattern)
├── serve.py             # AgentDeployment — Ray Serve base class for distributed agents
├── voice.py             # sentence_chunks() — TTS-ready sentence chunker
├── executors/
│   ├── base.py          # Executor ABC
│   └── local.py         # AsyncLocalExecutor — default, single-process
├── llm/
│   └── client.py        # LLMClient — LiteLLM wrapper with retry, streaming, normalization
├── state/
│   ├── base.py          # StateStore ABC
│   ├── memory.py        # InMemoryStore — dev/test only, not thread-safe
│   └── redis.py         # RedisStore — production, persistent, TTL-scoped
└── tools/
    ├── decorator.py     # @tool — auto-generates OpenAI function schema from type hints
    ├── registry.py      # ToolRegistry — maps names to callables, dispatches execution
    └── mcp_client.py    # MCPToolProvider — connects to external MCP servers
```

---

## 3. `_types.py` — Shared Type Definitions

**File:** `src/agentvault/_types.py`

All dataclasses and type aliases that cross module boundaries live here and
nowhere else. This is a deliberate structural rule: no module imports types
from another module's implementation file — everything flows through `_types.py`.

**Why a dedicated types module?**

Python's import system is acyclic — if `agent.py` imports from `_loop.py` and
`_loop.py` imports from `agent.py`, you get a circular import error. By
centralizing all shared types in a zero-dependency module, both `agent.py` and
`_loop.py` can import from `_types.py` without any circular dependency risk.

**Key types:**

```python
@dataclass
class Session:
    session_id: str
    messages: list[dict[str, Any]]   # OpenAI-format message history
    metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime
```

`Session.messages` stores the raw OpenAI-format message list. This is a
deliberate choice: we do not invent our own message schema — the LLM provider
format is the canonical format. This eliminates a translation layer and means
any developer familiar with OpenAI's API immediately understands the session
format.

**Session lifecycle methods:**

`Session` exposes three methods beyond the basic `add_message(role, content)`:

```python
def add_user_message(self, content: str) -> None
def add_assistant_message(self, content: str) -> None
def to_llm_messages(self, system_prompt: str) -> list[dict[str, Any]]
```

`to_llm_messages(system_prompt)` is the canonical way to prepare a session's
message history for an LLM call. It checks whether the first message is already
a system message — if so, it returns the list as-is (existing session, system
message already in history). If not (new session with empty messages), it
prepends the system prompt. This mirrors the behaviour in `_loop.py` and
prevents duplicate system messages on multi-turn conversations.

These methods exist so that all callers — `_loop.py`, `serve.py`'s streaming
methods, and external code — share a single definition of session lifecycle
behaviour. Before Phase 11, `serve.py` diverged from `_loop.py`'s session
management by calling methods that did not exist, causing `AttributeError` on
every streaming request.

```python
@dataclass
class ToolDefinition:
    name: str
    description: str
    schema: dict[str, Any]   # OpenAI function-calling schema
    fn: Callable             # The Python callable to execute
    is_async: bool           # Whether fn is a coroutine function
```

`ToolDefinition` bundles the schema (for sending to the LLM) with the callable
(for execution). The registry maps tool names to `ToolDefinition` objects,
giving it both pieces from a single lookup.

**Design constraint:** `_types.py` has zero external dependencies. If it ever
needs to import from `pydantic` or any other package, that's a signal that
the type probably belongs somewhere else.

---

## 4. `errors.py` — Exception Hierarchy

**File:** `src/agentvault/errors.py`

```
AgentVaultError
├── ConfigurationError           # Bad constructor args, removed API (RayExecutor)
├── MaxIterationsError           # Loop hit cap without producing a response
├── VerificationError            # Verifier rejected after all retries
├── AgentTimeoutError            # Global per-request timeout exceeded
├── StateStoreError
│   ├── StateConnectionError     # Cannot reach Redis
│   └── StateSerializationError  # Redis data is corrupt/unparseable
├── LLMError
│   ├── LLMConnectionError       # Network/timeout to LLM provider
│   ├── LLMRateLimitError        # 429 after all retries
│   └── LLMContextLengthError    # Input exceeds context window
└── ToolError
    ├── ToolDefinitionError      # @tool validation failure (no docstring, bad sig)
    └── ToolExecutionError       # Tool execution failed catastrophically
```

**Why a hierarchy?**

Callers can catch at any level of specificity:
- `except AgentVaultError` — catch all agent errors
- `except LLMError` — catch all LLM-specific errors
- `except LLMRateLimitError` — handle only rate limits

This is the standard Python exception hierarchy pattern. The alternative —
a flat list of unrelated exceptions — forces callers to enumerate every
exception type or use bare `except Exception`, both of which are bad.

Note that `ToolExecutionError` exists in the hierarchy but is **not raised**
by `ToolRegistry.execute()`. Tool errors are caught and returned as error
strings instead (so the LLM can see and react to the failure). This is a
deliberate design: tool failures are non-fatal by default.

---

## 5. `config.py` — Validated Agent Configuration

**File:** `src/agentvault/config.py`

`AgentConfig` is a frozen Pydantic `BaseModel` that holds all agent parameters
after validation. Created once in `Agent.__init__()` and in `AgentDeployment.__init__()`.

```python
class AgentConfig(BaseModel):
    model_config = ConfigDict(frozen=True)   # immutable after creation
    name: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    system_prompt: str = Field(..., min_length=1)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    max_iterations: int = Field(default=10, ge=1, le=100)
    max_retries: int = Field(default=3, ge=0, le=10)
    timeout: float = Field(default=120.0, gt=0)
```

**Why frozen?**

An agent should not be able to change its own configuration mid-run. Mutable
configuration is a source of race conditions in concurrent async code. Frozen
Pydantic models raise `ValidationError` on any attribute assignment attempt.

**Why Pydantic instead of a dataclass?**

Pydantic gives free field validation (`ge=`, `le=`, `min_length=`) that
dataclasses do not. The alternative — writing manual `if temperature < 0`
checks in `__init__` — is boilerplate that gets forgotten.

**Why a separate Config object instead of storing attrs directly on Agent?**

Because `AgentDeployment` (the Ray Serve path) needs the same validated config
without subclassing `Agent`. Having `AgentConfig` as a separate, passable
struct avoids coupling the config validation to the `Agent` class.

---

## 6. `logging.py` — Structured Logging + OTel

**File:** `src/agentvault/logging.py`

All logs are emitted as single-line JSON. Every log record has:
- `timestamp` — ISO 8601 from `logging.Formatter.formatTime`
- `level` — WARNING / INFO / ERROR
- `logger` — module `__name__`
- `message` — the event name (e.g., `"llm.call.start"`)
- `data` — arbitrary structured fields passed via `**data`

```python
log_event(logger, "tool.execute.end",
    tool_name="search", latency_ms=45.2, success=True)
# →  {"timestamp": "...", "level": "INFO", "logger": "agentvault.tools.registry",
#      "message": "tool.execute.end", "data": {"tool_name": "search", ...}}
```

**Why JSON logs instead of human-readable?**

Machine-parseable logs are searchable in any log aggregation system (Datadog,
Grafana Loki, Elasticsearch). Human-readable logs are not queryable without
parsing. In production, you always want structured logs.

**OTel integration:**

If `opentelemetry-api` is installed, `log_event()` also sets span attributes
on the current OTel span. `SpanContext` is a context manager that starts and
ends an OTel span if OTel is available, and is otherwise a no-op.

The OTel integration is **zero-cost when not installed** — the `try/import`
at module load time sets a `_OTEL_AVAILABLE` flag, and all OTel code paths
are behind `if _OTEL_AVAILABLE` checks. No runtime penalty.

**Why `logger.propagate = False`?**

Without this, a log record would be handled by our `_StructuredFormatter`
*and* propagated to the root logger (which might have a different handler,
outputting duplicate logs in a different format). Preventing propagation
ensures exactly one handler processes each record.

---

## 7. `tools/decorator.py` — `@tool` Decorator

**File:** `src/agentvault/tools/decorator.py`

The `@tool` decorator transforms a Python function into an agent tool by:
1. Validating the function (docstring required, no `*args`/`**kwargs`)
2. Introspecting type hints via `typing.get_type_hints()`
3. Building an OpenAI function-calling JSON schema from those hints
4. Attaching the schema + callable as `fn.__tool_definition__`

```python
@tool
def search(query: str, max_results: int = 5) -> str:
    """Search the web for information."""
    return requests.get(f"...").text

# What the LLM sees:
# {
#   "type": "function",
#   "function": {
#     "name": "search",
#     "description": "Search the web for information.",
#     "parameters": {
#       "type": "object",
#       "properties": {
#         "query": {"type": "string"},
#         "max_results": {"type": "integer"}
#       },
#       "required": ["query"]
#     }
#   }
# }
```

**Type mapping handled:**

| Python type | JSON Schema |
|:--|:--|
| `str` | `{"type": "string"}` |
| `int` | `{"type": "integer"}` |
| `float` | `{"type": "number"}` |
| `bool` | `{"type": "boolean"}` |
| `list[T]` | `{"type": "array", "items": <T>}` |
| `Optional[T]` | unwrapped to `<T>` |
| `Enum` subclass | `{"type": "string", "enum": [...]}` |
| anything else | fallback `{"type": "string"}` |

**Why docstring required?**

The docstring becomes the tool's `description` in the LLM schema. The LLM
uses this description to decide when and how to call the tool. A tool without
a description is essentially invisible to the LLM. Enforcing the requirement
at decoration time (rather than at runtime) means the error is caught during
development, not during a live agent run.

**Why `*args`/`**kwargs` disallowed?**

OpenAI's function-calling format requires an explicit schema with named
parameters. A variadic function has no fixed schema. Attempting to auto-generate
one would produce meaningless JSON that the LLM could not use correctly.

**The `__tool_definition__` attribute pattern:**

Rather than maintaining a global registry, `@tool` attaches the definition
directly to the function object. The `ToolRegistry` reads it on registration.
This means:
- Tool definitions travel with the function wherever it goes
- No global state means no import-order issues
- The same function can be registered with multiple registries

---

## 8. `tools/registry.py` — Tool Registry and Dispatch

**File:** `src/agentvault/tools/registry.py`

`ToolRegistry` is the central dispatcher for all tool execution. It holds
both local tools (registered via `register(fn)`) and external tools (from
`ToolProvider` instances like `MCPToolProvider`).

### The `ToolProvider` ABC

```python
class ToolProvider(ABC):
    async def list_tools(self) -> list[ToolDefinition]: ...
    async def execute(self, name: str, arguments: dict) -> str: ...
```

This interface decouples tool execution from tool sourcing. `ToolRegistry`
itself is a `ToolProvider` (implements the same interface), which means
registries can be nested or composed. `MCPToolProvider` is a second concrete
implementation.

### Dispatch routing

```python
self._tools: dict[str, ToolDefinition]   # all tools (local + provider)
self._provider_map: dict[str, ToolProvider]  # provider-owned tools only
```

When `execute(name, args)` is called:
1. Look up `name` in `_tools` — error if not found
2. Check `_provider_map[name]` — if present, delegate to the provider
3. Otherwise, execute the local `ToolDefinition.fn` directly

This gives a single `execute()` call that transparently handles both local
Python functions and remote MCP server calls.

### Provider initialisation — loop-aware dispatch

`ToolRegistry.__init__` resolves tool definitions from `ToolProvider` instances
at construction time (synchronously). Two contexts must be handled:

```python
try:
    asyncio.get_running_loop()
    _in_async_context = True
except RuntimeError:
    _in_async_context = False

for provider in (tool_providers or []):
    if _in_async_context:
        definitions = provider.list_tools_sync()  # Ray Actor context
    else:
        definitions = asyncio.run(provider.list_tools())  # local startup
```

`asyncio.get_running_loop()` raises `RuntimeError` when no loop is running,
and returns the loop when one is. This is the documented Python API for loop
detection. Inside a Ray Actor (which has a running event loop), `asyncio.run()`
would raise `RuntimeError: This event loop is already running`. The
`list_tools_sync()` path avoids this by using a blocking HTTP client instead.

### Concurrent tool execution in `_loop.py`

The loop calls `asyncio.gather(*[execute_tool_call(...) for tc in tool_calls])`.
This means if the LLM calls multiple tools in one turn, they all execute
concurrently. For local tools, this is fine. For MCP tools, this sends
concurrent HTTP requests to the MCP server — also fine as long as the server
supports concurrent requests (all standard MCP servers do).

### The `_MAX_TOOLS = 128` limit

OpenAI's function-calling has a soft limit on the number of tools in a single
request (typically 128). We enforce this at registration time rather than
letting the API call fail with an opaque error at runtime.

---

## 9. `tools/mcp_client.py` — MCP Tool Provider

**File:** `src/agentvault/tools/mcp_client.py`

`MCPToolProvider` implements `ToolProvider` for any MCP-compatible external
tool server. The MCP (Model Context Protocol) protocol is a standard JSON-RPC
protocol for tool servers.

### The connection lifecycle

```
AgentDeployment.__init__()
  └── ToolRegistry.__init__(tool_providers=[MCPToolProvider("http://...")])
        └── MCPToolProvider.list_tools_sync()   # called once at Actor startup
              └── POST / {"method": "tools/list"} (via httpx.Client, synchronous)
                    → discover all tools → register in ToolRegistry

  Per-request: tool execution via self._client (httpx.AsyncClient, persistent)
```

Two HTTP clients are involved:

1. **`httpx.AsyncClient` (`self._client`)** — created once in `__init__` and
   reused for all tool execution calls. This is the hot connection that avoids
   per-call TCP handshake overhead.

2. **`httpx.Client` (sync, short-lived)** — created only inside
   `list_tools_sync()` at Actor startup, then immediately closed. This exists
   solely because `asyncio.run()` cannot be called inside a running event loop
   (Ray Actor context). The sync client is the correct httpx idiom for blocking
   HTTP in a synchronous context.

### Schema normalization

MCP tools return schemas in `inputSchema` format (JSON Schema). OpenAI expects
schemas in `parameters` format. `_mcp_tool_to_definition()` normalizes this:

```python
# MCP server returns:
{"name": "search", "description": "...", "inputSchema": {"type": "object", ...}}

# We produce:
ToolDefinition(name="search", schema={"type": "function", "function": {"parameters": ...}})
```

### The sentinel function pattern

`ToolDefinition.fn` is required to be non-None (the dataclass doesn't have a
`None` option for `fn`). For MCP tools, `fn` is never called — execution goes
through `MCPToolProvider.execute()` via `ToolRegistry._provider_map`. We
store `_mcp_sentinel` as a placeholder that raises `RuntimeError` if ever
called directly. This gives a clear error message if the routing logic breaks.

### MCP text content extraction

MCP responses return `"content": [{"type": "text", "text": "..."}]` blocks.
We extract all text blocks and join them with newlines. Non-text blocks
(images, binary data) are silently ignored — an agent that receives binary
tool results cannot do anything useful with them anyway.

---

## 10. `state/base.py` — StateStore ABC

**File:** `src/agentvault/state/base.py`

Three abstract methods:
- `get(session_id) -> Session | None` — load or return None
- `save(session) -> None` — persist (upsert)
- `delete(session_id) -> None` — remove (no-op if not found)

**Why return `None` instead of raising on missing sessions?**

A missing session is not an error — it is the correct initial state for a
new conversation. Raising would force callers to wrap every `get()` call in
`try/except`. Returning `None` lets callers write:

```python
session = await store.get(session_id)
if session is None:
    session = Session(session_id=session_id, ...)
    session.add_message("system", system_prompt)
```

**Why not `load()` as the method name?**

`get()` is the conventional name for a key-value lookup in Python (`dict.get()`,
Redis `GET`). `load()` implies deserialization complexity. We do serialize,
but the name should reflect the operation's semantics (retrieve by key), not
its implementation. Note: `serve.py` previously called `state_store.load()` —
a name that was considered during design but not adopted. This caused
`AttributeError` on all streaming requests. Fixed in Phase 11.

**Save frequency:**

`save()` is called after every tool execution round (durable checkpointing)
and once at the end of each request. Multiple saves can occur per request.
Operators sizing Redis connection pools and write throughput should account
for this — not assume a flat two-round-trips-per-request budget.

---

## 11. `state/memory.py` — InMemoryStore

**File:** `src/agentvault/state/memory.py`

A simple `dict`-backed `StateStore` for development and testing. On
initialization, emits a `WARNING` log:

```
InMemoryStore is not thread-safe and should not be used in production HTTP
servers. Use RedisStore for concurrent workloads.
```

This is the right behavior: warn loudly at construction time so developers
see it in their logs immediately, rather than discovering it during a load test.

**Why keep it at all?**

`InMemoryStore` is the default for `Agent()` when no `state_store` is provided.
Without it, the most common developer workflow (`Agent(name="x", model="y", ...)`)
would require a Redis instance — which is a significant setup barrier for
getting started. Development ease is a valid engineering concern.

---

## 12. `state/redis.py` — RedisStore

**File:** `src/agentvault/state/redis.py`

Production session store. Sessions are stored as JSON strings under keys of
the form `agentvault:session:<session_id>` with a configurable TTL (default 1 hour).

### The dead-letter pattern for corrupt sessions

```python
async def get(self, session_id: str) -> Session | None:
    ...
    except (json.JSONDecodeError, KeyError) as e:
        # Rename corrupted key before raising
        corrupt_key = f"corrupt:{self._key(session_id)}"
        await self._client.rename(self._key(session_id), corrupt_key)
        raise StateSerializationError(...)
```

When a session cannot be deserialized:
1. The corrupt data is renamed to `corrupt:agentvault:session:<id>` rather than deleted
2. The next request for that `session_id` gets a fresh session (key is gone)
3. The corrupt data is preserved for post-incident debugging

This is fail-closed (raises) rather than fail-open (returning None and silently
losing the session). Fail-open would cause silent data loss that is invisible
in logs.

### Connection lifecycle

`aioredis.from_url()` creates a connection pool, not a single connection.
The pool handles reconnection automatically. `RedisStore.close()` drains the
pool. In `AgentDeployment`, `close()` should be called in the Actor's shutdown
hook — currently this is not wired (see Known Gaps).

---

## 13. `llm/client.py` — LLM Client

**File:** `src/agentvault/llm/client.py`

Wraps `litellm.acompletion()` to provide:
1. A unified interface for all LLM providers (OpenAI, Anthropic, Google, etc.)
2. Structured logging at call boundaries
3. Normalized error types (translating LiteLLM exceptions to AgentVault errors)
4. An `LLMResponse` return type instead of raw LiteLLM response objects

**Why LiteLLM instead of OpenAI's SDK directly?**

LiteLLM provides a single API for 100+ LLM providers with a common calling
convention. Using the OpenAI SDK directly would lock AgentVault to OpenAI
models. LiteLLM handles provider-specific differences (authentication formats,
rate limit headers, streaming formats) transparently.

### `chat()` — Non-streaming

Standard request/response. Returns `LLMResponse` with content, tool calls,
usage, and latency. All LiteLLM exceptions are caught and mapped to AgentVault
error types:
- `ContextWindowExceededError` → `LLMContextLengthError`
- `RateLimitError` → `LLMRateLimitError`
- `Timeout`, `APIConnectionError`, `ServiceUnavailableError` → `LLMConnectionError`

### `stream_chat()` — Streaming

Yields raw text delta strings as the LLM produces them. Emits a special
sentinel string `"__TOOL_CALLS__"` when `finish_reason == "tool_calls"` is
detected mid-stream.

**Why a sentinel string instead of a structured event?**

The streaming caller needs to know when to break out of the token loop and
switch to a non-streaming fallback for tool call argument parsing. Using a
sentinel string keeps the generator's return type uniformly `AsyncGenerator[str, None]`
rather than `AsyncGenerator[str | ToolCallsSignal, None]`, which would require
a Union type and isinstance checks in the caller. The sentinel is an internal
implementation detail — callers should never see it in production output.

**The streaming + tool calls trade-off:**

When the LLM decides to call a tool mid-stream, the tool call arguments arrive
as streaming deltas (fragmented JSON). Parsing fragmented JSON from a stream
requires a stateful delta accumulator — significant complexity for an edge case.

Instead: detect the `tool_calls` finish reason, discard any accumulated tokens,
break the stream, and issue one non-streaming fallback call to get the complete
structured tool call. This costs one extra LLM round-trip when tools are invoked
during streaming, in exchange for zero streaming-JSON-parsing complexity.

---

## 14. `executors/base.py` — Executor ABC

**File:** `src/agentvault/executors/base.py`

```python
class Executor(ABC):
    @property
    @abstractmethod
    def is_distributed(self) -> bool: ...

    @abstractmethod
    async def execute(
        self,
        run_fn: Callable[..., Coroutine[Any, Any, Any]],
        *args: Any,
        **kwargs: Any,
    ) -> Any: ...
```

The `Executor` abstraction decouples the agent loop from its execution context.
`Agent.run()` calls `self._executor.execute(run_agent_loop, **kwargs)` — it
does not care whether that happens in the same process, a thread pool, or a
remote worker.

**Why does the ABC still exist when `RayExecutor` was removed?**

`AsyncLocalExecutor` still implements it. The ABC enforces that any future
executor (e.g., a `ProcessPoolExecutor` wrapper for CPU-heavy tools) provides
the same interface. One concrete implementation justifies an ABC when the
interface is a published contract that external code depends on.

---

## 15. `executors/local.py` — AsyncLocalExecutor

**File:** `src/agentvault/executors/local.py`

```python
class AsyncLocalExecutor(Executor):
    is_distributed = False

    async def execute(self, run_fn, *args, **kwargs):
        return await run_fn(*args, **kwargs)
```

The default executor. It is literally just `await run_fn(...)`. The indirection
exists so that `Agent.run()` never directly calls `run_agent_loop()` — the
executor is the seam. This makes it possible to swap in a different executor
in tests or for different deployment scenarios.

---

## 16. `_loop.py` — Core Reason → Act → Observe Loop

**File:** `src/agentvault/_loop.py`

This is the most important file in the codebase. Everything else is scaffolding;
this is the agent's actual behaviour.

### Why a free function instead of a method?

`run_agent_loop` is defined as a module-level async function, not a method on
`Agent`. This is deliberate: when `AsyncLocalExecutor.execute(run_fn, ...)` is
called, it passes `run_fn` to itself without capturing the `Agent` instance.
If `run_agent_loop` were a bound method, the `Agent` object would be captured
in the closure — which would prevent the clean separation that `AgentDeployment`
relies on (it calls `run_agent_loop` directly without going through `Agent` at all).

### The loop structure

```python
for iteration in range(1, max_iterations + 1):

    # 1. REASON: call LLM
    response = await llm_chat(messages=session.messages, tools=tool_schemas)

    # 2. If tool calls → ACT
    if response.tool_calls:
        # Append assistant message with tool call metadata
        session.messages.append({...})
        # Execute all tools concurrently
        results = await asyncio.gather(*[execute_tool_call(tc...) for tc in tool_calls])
        # Append tool results
        for result in results:
            session.messages.append({"role": "tool", ...})
        # Checkpoint: save session state after every tool execution round
        await state_store.save(session)
        continue   # loop again: LLM sees tool results and responds

    # 3. Text response → OBSERVE
    content = response.content or ""
    session.add_message("assistant", content)

    # Optional: verify
    if verifier:
        verdict = await verifier(content)
        if not verdict.passed:
            # Inject feedback and loop again
            session.add_message("user", f"Fix: {verdict.feedback}")
            await state_store.save(session)
            continue

    # Optional: parse structured output
    if output_schema:
        parsed = output_schema.model_validate_json(content)
        await state_store.save(session)
        return parsed

    # Final text response
    await state_store.save(session)
    return content

# Exhausted all iterations
await state_store.save(session)
raise MaxIterationsError(...)
```

### Per-iteration checkpointing

State is saved after every tool execution round (not just at the end). If the
process crashes after iteration 3 of 10, the next request for the same
`session_id` will resume from iteration 3's state rather than starting over.
This is durable checkpointing — a production requirement for long-running tasks.

### Concurrent tool execution

```python
results = await asyncio.gather(*[
    execute_tool_call(call_id=tc.id, name=tc.name, arguments=tc.arguments)
    for tc in response.tool_calls
])
```

When the LLM calls multiple tools in one turn (which modern models do regularly
to parallelize sub-tasks), they execute concurrently. `asyncio.gather` launches
all coroutines simultaneously and waits for all to complete. For IO-bound tools
(API calls, database queries), this is a significant latency win over sequential
execution.

### The verifier retry mechanism

When a verifier rejects a response, the loop injects a "fix" message into the
session and calls the LLM again. The LLM sees its own rejected output and the
feedback, and attempts to produce a better response. This is a feedback loop —
the LLM corrects itself based on domain-specific rules without any change to
the loop logic.

### Tool call argument serialization

```python
"arguments": str(tc.arguments),   # NOT json.dumps
```

The `arguments` field in the session's `tool_calls` list is stored as
`str(dict)` rather than JSON. This is a minor inconsistency with OpenAI's
format (which expects a JSON string). It works because the session messages
are only re-read by the LLM, not parsed by our code. However it could cause
issues with LLM providers that strictly validate the message format.

---

## 17. `agent.py` — The Agent Class

**File:** `src/agentvault/agent.py`

`Agent` is the user-facing class for local single-process deployments. It
assembles the components:

```python
Agent(name, model, system_prompt, tools, state_store, executor, verifier, ...)
   → AgentConfig          # validated config
   → ToolRegistry(tools)  # registers @tool functions
   → state_store or InMemoryStore()
   → executor or AsyncLocalExecutor()
   → LLMClient(model, temperature, ...)
```

`Agent.run()` calls `executor.execute(run_agent_loop, **all_kwargs)` wrapped
in `asyncio.wait_for(timeout=...)` for the global timeout.

`Agent.run_sync()` provides a sync entry point for scripts and Jupyter
notebooks. It uses `asyncio.run()` if no event loop is running, or attempts
`nest_asyncio` if inside an existing loop.

**The `is_distributed` guard:**

```python
if getattr(self._executor, "is_distributed", False):
    raise ConfigurationError("RayExecutor is no longer supported. Use AgentDeployment...")
```

This guard gives a clear migration error if someone passes the old `RayExecutor`.
The old executor file still exists on disk (a known issue in the audit), but
even if it is imported and instantiated, this guard fires before any damage
can be done.

---

## 18. `orchestrator.py` — Multi-Agent Orchestration

**File:** `src/agentvault/orchestrator.py`

`Orchestrator` implements the **agent-as-tool** pattern for multi-agent systems.
Each sub-agent is exposed to the coordinator LLM as a tool it can call.

```python
def _agent_to_tool_schema(agent: Agent) -> dict:
    return {
        "type": "function",
        "function": {
            "name": f"delegate_to_{agent.name}",
            "description": f"Delegate a task to the '{agent.name}' agent. Specialty: ...",
            "parameters": {"type": "object", "properties": {"task": ...}}
        }
    }
```

The coordinator LLM sees `delegate_to_researcher`, `delegate_to_writer` as
callable tools. When it calls one, the orchestrator runs that sub-agent with
the given `task` string and returns its response as a tool result. The coordinator
LLM then synthesizes a final response from all sub-agent outputs.

**Why agent-as-tool instead of graph-based orchestration?**

Graph-based orchestration (e.g., LangGraph, Prefect) requires the developer to
define explicit routing logic — "if researcher returns X, call writer with Y".
This is unnecessary complexity when the routing decision itself is what LLMs
are good at. Exposing agents as tools lets the coordinator LLM decide which
agent to call, in what order, and how many times, using natural language.
No graph definition required.

**Sub-agent isolation:**

Sub-agents are independent `Agent` instances with their own `state_store` and
`LLMClient`. They can use different models, different tools, and different Redis
databases. The orchestrator does not impose any shared state.

**Concurrent delegation:**

```python
results = await asyncio.gather(*tasks)
```

When the coordinator LLM delegates to multiple sub-agents in one turn, all
delegations run concurrently. A `researcher + writer` pipeline that would take
20s sequentially takes 10s if both run in parallel (assuming the tasks are
independent).

**Per-iteration checkpointing (Phase 11 fix):**

After `asyncio.gather(*tasks)` resolves, the orchestrator saves the session
before looping:

```python
for result in results:
    session.messages.append({"role": "tool", "tool_call_id": ..., "content": ...})
await self._state_store.save(session)  # checkpoint before continuing
continue
```

This mirrors `_loop.py`'s per-iteration checkpointing. Without it, an Actor
crashe after sub-agent calls but before final synthesis would lose all delegated
results. The save cost is one Redis `SET` per coordination round — negligible
compared to the sub-agent latency.

---

## 19. `serve.py` — Ray Serve Distributed Deployment

**File:** `src/agentvault/serve.py`

`AgentDeployment` is the base class for Ray Serve deployments. It replaces the
failed `RayExecutor` pattern.

### Why `RayExecutor` failed

`RayExecutor` tried to serialize the agent's tool registry (including Python
callables with captured closures) into a Ray remote task. Python callables
that capture database connections, file handles, or other non-serializable
state cannot cross the `cloudpickle` boundary that Ray uses for serialization.
Every call established a new Redis connection. There was no state between calls.

### What `AgentDeployment` does differently

An `AgentDeployment` is a persistent Ray Actor. It initializes once when Ray
Serve boots it:

```python
def __init__(self, redis_url, model, system_prompt, tools, tool_providers, ...):
    self._state_store = RedisStore(url=redis_url)  # single connection pool, shared
    self._llm = LLMClient(model=model, ...)        # single client, shared
    self._tool_registry = ToolRegistry(tools, tool_providers=tool_providers)
    # tools are native Python objects — never serialized
```

Every HTTP request routed to this Actor reuses the same connections and tool
registry. Tools are loaded natively in the Actor's Python process — they are
never serialized or sent over the network.

### Non-streaming: `__call__(request)`

The main HTTP handler. Reads `session_id` and `input_text` from the JSON body,
runs `run_agent_loop()` with a timeout, and returns the result as JSON.

### Streaming: `stream(request)`

Returns a `StreamingResponse` with `media_type="text/event-stream"` (SSE).

The SSE stream emits three event types:

```
event: reasoning_step
data: {"type": "tool_call", "tool": "search", "args": {...}}

event: reasoning_step
data: {"type": "tool_result", "tool": "search", "result": "..."}

event: token
data: {"delta": "Here"}

event: token
data: {"delta": " are"}

event: done
data: {}
```

**Why two event types?**

Tool call/result events are non-streaming (complete JSON objects emitted
once per tool call). Final response tokens are streaming (one delta per event).
Separating them lets clients handle them differently:
- Web UIs: show reasoning steps in a collapsible "thinking" panel;
  stream tokens to the text area
- Voice pipelines: ignore `reasoning_step` events; pipe `token` events
  through `sentence_chunks()`

**Session initialisation in streaming methods (Phase 11 fix):**

Both `stream()` and `stream_tokens()` now mirror `_loop.py`'s session
initialisation exactly:

```python
session = await self._state_store.get(session_id)  # was: self._state_store.load()
if session is None:
    session = Session(session_id=session_id, metadata=metadata)
    session.add_message("system", self._config.system_prompt)  # new sessions only
session.add_user_message(input_text)
```

Previously `serve.py` used `state_store.load()` (method does not exist —
`AttributeError`) and `Session(agent_name=...)` (field does not exist —
`TypeError`). Both are now fixed.

**Assistant message before tool results (Phase 11 fix):**

When the LLM calls tools mid-stream, the non-streaming fallback call returns
a structured `LLMResponse`. The assistant message with its `tool_calls` list
must be appended to `messages` **before** any tool result messages. This is
an OpenAI API contract requirement — violating it causes `400 Bad Request`:

```python
messages.append({
    "role": "assistant",
    "content": llm_response.content or "",
    "tool_calls": [{"id": tc.id, "type": "function", ...} for tc in llm_response.tool_calls],
})
# THEN append tool results:
for tc in llm_response.tool_calls:
    result = await self._tool_registry.execute_tool_call(tc.id, tc.name, tc.arguments)
    messages.append({"role": "tool", "tool_call_id": tc.id, "content": result.result})
```

### `stream_tokens()` — Voice helper

An async generator that yields raw token strings (no SSE encoding). This is
the bridge to `voice.py`. Developers call:

```python
async for sentence in sentence_chunks(agent.stream_tokens(sid, text)):
    audio = await tts.speak(sentence)
```

---

## 20. `voice.py` — TTS Voice Pipeline Utility

**File:** `src/agentvault/voice.py`

`sentence_chunks()` buffers a raw LLM token stream and yields complete,
TTS-ready sentence strings.

```python
async def sentence_chunks(
    token_stream: AsyncGenerator[str, None],
    flush_on_newline: bool = True,
    min_chunk_length: int = 5,
) -> AsyncGenerator[str, None]:
```

**Why sentence-level chunks and not raw tokens?**

TTS models require complete, phonetically sensible text to produce natural-sounding
speech. Individual tokens like `"Base"`, `"d on"`, `" my"`, `" research..."` produce
robotic, stuttered audio. Sentence-level chunks give the TTS the minimum context
needed to render prosody correctly.

**The dual-flush approach:**

1. **Regex flush** on sentence-ending punctuation (`.!?…`):
   ```python
   _SENTENCE_END = re.compile(r'(?<=[.!?…])\s+|(?<=[.!?…])$')
   ```
   Uses a lookbehind assertion so the punctuation stays attached to the sentence.

2. **Newline flush** (optional, default on): Agents that format responses with
   line breaks (markdown lists, code output) need their lines flushed as complete
   chunks. Without newline flushing, a bulleted list would be buffered until the
   end of the response.

**`min_chunk_length`:**

Prevents yielding very short fragments like `"Ok."` or `"Yes."` as standalone
TTS chunks. Set to 5 characters by default.

**Zero external dependencies:**

`voice.py` imports only `re` and `typing` from the standard library. AgentVault
does not depend on any specific TTS provider. The developer wires their own TTS
client to `sentence_chunks()`.

---

## 21. `__init__.py` — Public API Surface

**File:** `src/agentvault/__init__.py`

Everything exported from the top-level `agentvault` package:

```python
from agentvault import (
    # Core
    Agent,
    # Errors
    AgentVaultError, MaxIterationsError, VerificationError,
    # Multi-agent
    Orchestrator, OrchestratorError,
    # Tools
    tool, MCPToolProvider,
    # State
    InMemoryStore, RedisStore,
    # Executors
    AsyncLocalExecutor,
    # Types
    Session, VerifierResult, ToolCall, LLMResponse, ToolResult,
    # Distributed
    AgentDeployment,
    # Voice
    sentence_chunks,
)
```

The `__all__` list is explicit — no accidental re-exports from transitive imports.
The `__version__` constant is defined here for `pip show agentvault` and
`importlib.metadata.version()` compatibility.

---

## 22. How the Pieces Fit Together

### Local single-agent request

```
await agent.run("query")
  → agent._executor.execute(run_agent_loop, session_id=..., ...)
      → AsyncLocalExecutor just awaits run_agent_loop(...)
          → state_store.get(session_id)
          → llm.chat(session.messages, tool_schemas)
          → if tool_calls: tool_registry.execute_tool_call(...)
          → state_store.save(session)
          → return content
```

### Distributed Ray Serve request

```
HTTP POST /agent {"session_id": "...", "input_text": "..."}
  → Ray Serve routes to AgentDeployment Actor (persistent process)
      → AgentDeployment.__call__(request)
          → run_agent_loop(
                state_store=self._state_store,   # hot Redis connection
                llm_chat=self._llm.chat,         # hot LLM client
                execute_tool_call=self._tool_registry.execute_tool_call,
            )
          → return JSONResponse(...)
```

### MCP tool call

```
tool_registry.execute("search_github", {"query": "..."})
  → self._provider_map["search_github"] = mcp_provider
  → mcp_provider.execute("search_github", {"query": "..."})
      → POST http://github-mcp:8080/ {"method": "tools/call", ...}
      → return "result text"
```

### Voice streaming

```
async for sentence in sentence_chunks(agent.stream_tokens(sid, "Explain Redis")):
  audio = await tts.speak(sentence)
  → sentence_chunks buffers tokens from stream_tokens
  → flushes on "." → yields "Redis is an in-memory data structure store."
  → flushes on "." → yields "It is used as a cache."
```

---

## 23. What to Watch in Production

| Signal | Meaning | Where to look |
|:--|:--|:--|
| `llm.call.end` with `has_tool_calls=true` | Tool call round-trip | `_loop.py` loop iteration |
| `tool.execute.end` with `success=false` | Tool returned error | `ToolRegistry.execute()` |
| `agent.run.end` with high `total_latency_ms` | Slow tool or LLM | Compare `llm.call.end` vs `tool.execute.end` latency |
| `verifier.check` with `passed=false` repeated | LLM can't satisfy verifier | May need to refine verifier or prompt |
| `StateSerializationError` | Corrupt session in Redis | `corrupt:agentvault:session:*` keys in Redis |
| `StateConnectionError` | Redis unreachable | Network between Ray Actor and Redis |
| `LLMRateLimitError` | Rate limited | Increase `max_retries` or add jitter |
| `MaxIterationsError` | Loop exhausted | Increase `max_iterations` or debug LLM prompt |

**Redis key patterns:**
- `agentvault:session:<id>` — live session
- `corrupt:agentvault:session:<id>` — session with deserialization failure; preserved for debugging

---

## 24. Known Gaps and Deferred Work

The following items are intentionally deferred. They are **not bugs** — they are
scope decisions made explicitly. All critical and moderate bugs from the Phase 11
audit have been fixed.

### Full reasoning-loop streaming (v3 deferred)

The current streaming implementation streams tokens for the **final** LLM
response only. Tool call execution is non-streaming — the `reasoning_step`
events are emitted atomically when a tool call finishes, not token by token.
v3 would stream the entire reasoning loop including tokens during intermediate
LLM calls, using `reasoning_token` events alongside `token` events. Deferred
because the complexity-to-value ratio is unclear without real user feedback
on the current streaming behaviour.

### Redis connection close not wired in `AgentDeployment`

`RedisStore.close()` is never called when a Ray Actor shuts down. Redis will
eventually detect the dropped connection and close it server-side (default
timeout: 300s). In a clean shutdown scenario, the connection pool should be
explicitly drained via a Ray lifecycle hook (`on_shutdown`).

### Tool call argument serialisation inconsistency

In `_loop.py` and both streaming paths, tool call arguments are stored as:
```python
"arguments": str(tc.arguments),   # NOT json.dumps
```
The OpenAI format specifies a JSON string. Using `str(dict)` works for
round-tripping through LLMs that don't strictly validate the format, but may
cause `400` errors with providers that do. A proper fix uses `json.dumps(tc.arguments)`.
Not fixed in Phase 11 to keep scope contained.

### Architecture context files at repo root

The `ray_architecture_context.md`, `ray_architecture_context_v2`, and
`ray_architecture_context_v3_workernode_solution(ray actor)` files are ADR
(Architecture Decision Record) scratchpads from the design process. They are
deliberately left at the repo root at the developer's request and will be moved
to `docs/adr/` before the first public git push.

### `README.md` not updated for distributed deployment

The `README.md` still documents the removed `RayExecutor` pattern in its
distributed deployment section. It should be updated to describe
`AgentDeployment` instead. Deferred to avoid scope creep in the audit cycle;
this is the highest-priority documentation task before any public release.

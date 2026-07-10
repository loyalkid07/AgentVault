# CHANGES.md — AgentVault v0.2.0

## Phase 11: Audit Bug Fixes (v0.2.0)

Fixes for all issues discovered in the full-repo audit conducted post-Phase 10.

### What changed

#### `src/agentvault/_types.py`
- **Added** `Session.add_user_message(content)` — convenience wrapper for `add_message("user", content)`.
- **Added** `Session.add_assistant_message(content)` — convenience wrapper for `add_message("assistant", content)`.
- **Added** `Session.to_llm_messages(system_prompt)` — returns the full message list ready for the LLM, prepending a system message if the session is new (no messages yet or first message is not system). Mirrors the session initialisation logic in `_loop.py`.

#### `src/agentvault/serve.py`
- **Fixed** `state_store.load()` → `state_store.get()` in both `stream()` and `stream_tokens()`. `StateStore.load()` does not exist on the ABC; this would have raised `AttributeError` on every streaming request.
- **Fixed** `Session(agent_name=...)` — `Session` has no `agent_name` field. Removed the spurious kwarg.
- **Fixed** session initialisation in both streaming methods now mirrors `_loop.py`: `get()`, create if None, add system message only for new sessions.
- **Fixed** missing assistant message (with `tool_calls` metadata) before tool result messages in `_generate()` and `stream_tokens()`. The OpenAI message format requires the assistant message with `tool_calls` to appear before any `role: tool` messages — omitting it causes API validation errors.
- **Fixed** `from typing import AsyncGenerator` scoped imports removed. `AsyncGenerator` is now imported at module level.
- **Fixed** `"StreamingResponse"` and `"AsyncGenerator[str, None]"` string annotations replaced with direct type references.

#### `src/agentvault/llm/client.py`
- **Fixed** `AsyncGenerator` moved to module-level import. Removed scoped `from typing import AsyncGenerator` that lived inside the function body.
- **Fixed** `stream_chat()` return annotation from `"AsyncGenerator[str, None]"` (string forward ref, wrong) to `AsyncGenerator[str, None]` (direct, correct).

#### `src/agentvault/tools/registry.py`
- **Fixed** `asyncio.run(provider.list_tools())` in `__init__` now detects whether an event loop is already running (`asyncio.get_running_loop()`). Inside a Ray Actor (running loop), it calls `provider.list_tools_sync()` instead. Outside (local startup), it falls back to `asyncio.run()` as before. This prevents `RuntimeError: This event loop is already running` at Actor startup.

#### `src/agentvault/tools/mcp_client.py`
- **Added** `MCPToolProvider.list_tools_sync()` — synchronous variant using `httpx.Client` (blocking). Used by `ToolRegistry.__init__` inside Ray Actors. A short-lived sync client is created for this one startup call; all subsequent tool calls use the persistent async client.

#### `src/agentvault/orchestrator.py`
- **Fixed** `await self._state_store.save(session)` added after tool execution in `_run_loop()` before `continue`. Previously the orchestrator did not checkpoint after tool execution, unlike `_loop.py`. A crash mid-reasoning would lose all tool call state.

#### `src/agentvault/state/base.py`
- **Fixed** `StateStore` docstring: removed incorrect "exactly two round-trips per request" claim. The agent saves after every tool execution round (durable checkpointing). Updated to reflect real save frequency and its implications for connection pool sizing.

#### `src/agentvault/agent.py`
- **Fixed** split import block: `errors` and `_loop` imports moved from a second block after `logger = get_logger(...)` to the first consolidated import section at the top. No functional change; resolves PEP 8 violation and static analysis confusion.

#### `src/agentvault/executors/ray.py`
- **Deleted** — zombie file. `RayExecutor` was removed in Phase 8 but the file remained on disk. Removed to prevent confusing direct imports by developers browsing the source tree.

#### `tests/test_agent.py`
- **Rewritten** as a proper `pytest` suite. All async test functions now use `@pytest.mark.asyncio`. The old `if __name__ == "__main__": asyncio.run(...)` pattern meant `pytest` collected the functions but never executed them (silent false pass).
- **Added** `Session` unit tests: `add_user_message`, `add_assistant_message`, `to_llm_messages` prepend logic, and no-double-prepend guard.
- **Added** `sentence_chunks` unit tests: basic sentence splitting, remainder flush, newline flush, `min_chunk_length` filtering, empty stream.

#### `pyproject.toml`
- **Bumped** version `0.1.0` → `0.2.0`. Breaking changes in Phases 8–11 (RayExecutor removed, new public API surface, streaming, MCP) warrant a minor version bump under semver.
- **Added** `[tool.pytest.ini_options]` with `asyncio_mode = "auto"`. pytest-asyncio auto mode eliminates the need to add `@pytest.mark.asyncio` to every individual test function.

### Why these changes

All changes in Phase 11 are bug fixes from the post-implementation audit. None of them change the intended architecture; they close the gap between what the code promises to do and what it actually does.

### What to check if something breaks

- **`AttributeError: 'RedisStore' object has no attribute 'load'`** — was caused by the `serve.py` `load()` bug. Now fixed. If you see this, check you're running the updated `serve.py`.
- **`TypeError: Session.__init__() got an unexpected keyword argument 'agent_name'`** — was caused by the old `Session(agent_name=...)` call in `serve.py`. Now fixed.
- **`RuntimeError: This event loop is already running`** inside `ToolRegistry.__init__`** — was caused by `asyncio.run()` inside a Ray Actor. Now fixed by the loop-detection + `list_tools_sync()` path.
- **OpenAI API `invalid_request_error: An assistant message with 'tool_calls' must be followed by tool messages`** — was caused by missing assistant message before tool results in the streaming path. Now fixed.

### What was deliberately not changed

- `executors/base.py` and `executors/local.py` — unchanged. The Executor ABC is correct; only `ray.py` was removed.
- `_loop.py` — unchanged. The core reasoning loop was not touched; only its consumers (`serve.py`) were fixed.
- Architecture context markdown files at repo root (`ray_architecture_context.md`, etc.) — deliberately left in place at user's request. Will be moved to `docs/adr/` before first public git push.
- `orchestrator.py`'s `_run_loop` tool call argument serialisation (`str(tc.arguments)` rather than `json.dumps`) — unchanged. Noted as a minor inconsistency in the audit but not fixed in this phase to keep scope contained.

---

## What Changed

### New Files (Complete Library)

| File                            | Purpose                                                                                    |
| :--------------------------------| :-------------------------------------------------------------------------------------------|
| `pyproject.toml`                | Project metadata, core deps (litellm, pydantic, httpx), optional extras (redis, ray, otel) |
| `src/agentvault/__init__.py`        | Public API exports (14 names)                                                              |
| `src/agentvault/_types.py`          | Shared types: Session, ToolCall, LLMResponse, VerifierResult, etc.                         |
| `src/agentvault/logging.py`         | Structured JSON logger + optional OTel span integration                                    |
| `src/agentvault/config.py`          | AgentConfig via Pydantic (frozen after creation)                                           |
| `src/agentvault/agent.py`           | Core Agent class with the Reasonâ†’Actâ†’Observe loop                                      |
| `src/agentvault/orchestrator.py`    | Multi-agent coordinator using agent-as-tool pattern                                        |
| `src/agentvault/tools/decorator.py` | `@tool` decorator: auto-generates OpenAI schemas from type hints                           |
| `src/agentvault/tools/registry.py`  | ToolRegistry + ToolProvider ABC (for future MCP)                                           |
| `src/agentvault/state/base.py`      | StateStore ABC                                                                             |
| `src/agentvault/state/memory.py`    | InMemoryStore (dev)                                                                        |
| `src/agentvault/state/redis.py`     | RedisStore (production, with TTL)                                                          |
| `src/agentvault/llm/client.py`      | LLMClient wrapping LiteLLM with retry + structured logging                                 |
| `src/agentvault/executors/base.py`  | Executor ABC                                                                               |
| `src/agentvault/executors/local.py` | AsyncLocalExecutor (default, zero overhead)                                                |
| `src/agentvault/executors/ray.py`   | RayExecutor (optional, horizontal scaling)                                                 |
| `README.md`                     | Usage docs with examples for every feature                                                 |

## Why

Each architectural decision was driven by production lessons learned from the AgentX ADK and Starter Kit:

- **Stateless agents (no in-memory session dict):** Eliminates the shared-actor race conditions and cross-user context bleeding encountered at Xcaliber Health.
- **Pluggable StateStore:** InMemoryStore for dev, RedisStore for prod. The interface exists so Postgres/DynamoDB can be added later without touching the core.
- **Pluggable Executor:** AsyncLocalExecutor for dev, RayExecutor for horizontal scaling. The executor receives a lightweight coroutine, never the full Agent object â€” avoiding the ADK's cloudpickle serialization nightmare.
- **@tool decorator:** PydanticAI-inspired auto-schema generation from type hints. Eliminates the boilerplate of manually writing OpenAI function schemas.
- **Optional verifier:** Addresses the SOTA gap where both the ADK and Starter Kit returned LLM outputs without any quality gate.
- **Optional structured outputs:** Pydantic-validated responses â€” a feature that PydanticAI popularized and both the ADK and Starter Kit lacked.
- **Agent-as-tool orchestration:** Simplest multi-agent pattern. Reuses existing tool-calling infra instead of introducing a message bus.
- **LiteLLM over raw httpx:** One dependency covers 100+ LLM providers. The ADK's Daft-based approach was over-engineered.

## What Was Deliberately Not Built (v1 Scope)

- **MCP support:** The `ToolProvider` interface is designed for it, but the actual MCP client is deferred to v2.
- **Durable checkpointing:** ~~State is saved at request boundaries only~~ â€” **this was fixed in Phase 7.** State is now saved at the end of every iteration inside the reasoning loop.
- **Streaming responses:** The LLM client waits for the full response. Streaming is a v2 feature.
- **FastAPI/HTTP serving:** Users bring their own server. The library doesn't bundle one.
- **Tool sandboxing:** Tools run in-process with full Python privileges. Out of scope for a library where developers define their own tools.

## What To Check If Something Breaks

| Symptom | Likely Cause | Where to Look |
|:---|:---|:---|
| `ImportError: Redis is not installed` | Missing optional dep | Install with `pip install agentvault[redis]` |
| `ImportError: Ray is not installed` | Missing optional dep | Install with `pip install agentvault[ray]` |
| `MaxIterationsError` | Agent stuck in a tool-calling loop | Check `max_iterations` config; inspect structured logs for repeated tool calls |
| `VerificationError` | Verifier keeps rejecting | Check verifier logic; increase `max_retries` |
| `LLMContextLengthError` | Session history too long | Implement message pruning or reduce `max_iterations` |
| Cross-user data leakage | Using `InMemoryStore` under concurrency | Switch to `RedisStore` â€” `InMemoryStore` is not thread-safe by design |
| Ray serialization errors | Passing non-serializable objects to RayExecutor | Ensure only JSON-serializable args cross the Ray boundary |

## Phase 1: Fix Ray Serialization Bug

### What changed
- **`src/agentvault/_loop.py`**: Extracted the core execution logic (`run_agent_loop` and `run_agent_loop_distributed`) out of `agent.py` into a separate module.
- **`src/agentvault/agent.py`**: Removed the bound method references that implicitly captured `self`. Updated `Agent.__init__` to fail fast if an incompatible state store or verifier is passed to a distributed executor.
- **`src/agentvault/executors/ray.py`**: Added explicit payload validation (`_validate_primitives`) to ensure only JSON-serializable primitives (and `tool_schemas`) cross the network boundary.
- **`tests/test_ray_serialization.py`**: Added a deterministic regression test that patches `ray.remote` to intercept the payload, proving that no heavy objects (like `Agent`, `ToolRegistry`, or `StateStore`) leak across the boundary and the payload remains under 10KB.

### Why
To fix a critical bug where `RayExecutor` was serializing the entire `Agent` object (including all tools, LLM clients, and memory) across the network. This caused massive performance bottlenecks and out-of-memory errors on workers. By enforcing an acyclic dependency graph and passing primitives, the remote worker can cleanly reconstruct the necessary stateless clients (like `RedisStore`) without carrying the weight of the main thread.

### What to check if something breaks
- **Symptom**: `ConfigurationError: RayExecutor only accepts primitive types...`
  - **Where to look**: You are passing a live object (like `InMemoryStore` or a python function) to `Agent()` while using `RayExecutor`. Distributed executors require serializable configs (like a Redis URL) instead.
- **Symptom**: Tests fail or Ray workers run out of memory.
  - **Where to look**: Check if any new properties added to `Agent.run` capture `self` or pass non-primitives to the executor.

## Phase 2: Error Hierarchy Correctness

### What changed
- **`src/agentvault/errors.py`**: Centralized all exceptions into a proper hierarchy under `AgentVaultError`.
- **`src/agentvault/agent.py` & `src/agentvault/_loop.py`**: Updated to import `MaxIterationsError` and `VerificationError` from `errors.py`.
- **`src/agentvault/tools/decorator.py`**: Updated to import `ToolDefinitionError` from `errors.py`.
- **`src/agentvault/llm/client.py`**: Updated to import LLM-specific exceptions from `errors.py`.
- **`src/agentvault/state/redis.py`**: Wrapped `redis.exceptions.ConnectionError` and `json.JSONDecodeError` to raise explicit `StateConnectionError` and `StateSerializationError` (failing closed instead of silently swallowing data corruption).

### Why
To provide a predictable, catchable error contract for developers using AgentVault. Scattering exceptions across modules makes them hard to discover and catch systematically. We explicitly changed the Redis store to fail closed on JSON decode errors rather than silently deleting corrupted sessions, ensuring that state failures are visible to the caller immediately.

### What to check if something breaks
- **Symptom**: Imports failing for old exception locations (e.g. `from agentvault.agent import MaxIterationsError`).
  - **Where to look**: Update caller code to `from agentvault.errors import ...`.
- **Symptom**: Redis throwing `StateSerializationError` instead of starting a fresh session.
  - **Where to look**: This is intentional. The session payload in Redis is corrupted, meaning manual intervention or explicit cache clearing by the caller is required.

### What was deliberately not changed
- We left the core string messages of the exceptions unchanged to avoid breaking log monitoring.


## Phase 3: Tool Registry Strictness

### What changed
- **`src/agentvault/tools/registry.py`**: Changed `ToolRegistry.register` to explicitly raise `ToolDefinitionError` if a tool with a duplicate name is registered, instead of just logging a warning and silently overwriting.

### Why
Following the principle of 'fail closed'. Silently overwriting tools can lead to confusing downstream LLM behavior where the agent calls a tool expecting one schema/logic but executes another. 

### What to check if something breaks
- **Symptom**: `ToolDefinitionError: Duplicate tool 'X' already registered` during agent initialization.
  - **Where to look**: Check the tool list passed to `Agent(tools=[...])`. You are passing two tools with the same function name.


## Phase 4: Global Timeout Enforcement

### What changed
- **`src/agentvault/agent.py`**: Wrapped the inner execution loop (both local and distributed variants) with `asyncio.wait_for(..., timeout=self._config.timeout)` inside `Agent.run()`. Raised a custom `AgentTimeoutError` if it triggers.

### Why
Previously, timeouts only applied to individual LLM network calls via litellm. If an external tool was poorly written and hung indefinitely (e.g. an infinite `while True` loop or a network request without a timeout), the agent loop would hang forever. Enforcing a global hard timeout on the entire 
un() execution ensures that production apps fail gracefully under all circumstances.

### What to check if something breaks
- **Symptom**: `AgentTimeoutError` thrown even though individual tools and LLM responses are fast.
  - **Where to look**: The global timeout spans *all* iterations combined. If `max_iterations` is large and you do many fast iterations, you might still hit the global cap. Increase the agent's `timeout` parameter on initialization.


## Phase 5: Minimum Viable Test Suite

### What changed
- **`tests/test_agent.py`**: Created a lightweight test suite that isolates the `Agent` class from the network by mocking `LLMClient.chat`. It contains tests for:
  1. Basic execution (prompt in, response out).
  2. Tool calling loops (prompt -> tool call -> tool execution -> tool response -> final response).
  3. Max iteration enforcement (proving it fails closed on infinite loops).
  4. Verification retries (proving it tries N times and fails closed on repeated rejection).

### Why
To lock down the correct behavior of the inner reasoning loop. Since testing LLM agents often costs money and depends on non-deterministic external networks, developers need a deterministic suite that asserts the infrastructure itself works.

### What to check if something breaks
- **Symptom**: Tests fail after modifying the agent loop.
  - **Where to look**: Check if you changed how session history is managed or when errors are raised. Update the mock responses in the test to reflect the new expected format.


## Phase 6: Top-Level Exports & Runnability

### What changed
- **`src/agentvault/__init__.py`**: Updated the module exports to correctly route `AgentVaultError`, `MaxIterationsError`, and `VerificationError` from `agentvault.errors` instead of `agentvault.agent`.

### Why
We centralized the errors in Phase 2, but failed to update the package's `__init__.py` which serves as the public API boundary. This ensures that users can still safely do `from agentvault import MaxIterationsError` without their code breaking after our internal refactoring.

### What to check if something breaks
- **Symptom**: `ImportError: cannot import name 'MaxIterationsError' from 'agentvault'`
  - **Where to look**: Check `src/agentvault/__init__.py` to ensure the __all__ list and the import statements match the actual module paths.


## Phase 7: Architecture Refinements

### What changed
- **`src/agentvault/_loop.py`**: Moved `await state_store.save(session)` inside the `while` loop to implement per-iteration checkpointing.
- **`src/agentvault/state/redis.py`**: Implemented a Dead Letter queue pattern for corrupted JSON. Instead of deleting the data, we `rename` the key to `corrupt:session_id` and raise `StateSerializationError`.
- **`src/agentvault/state/memory.py`**: Added a `logger.warning` to explicitly warn developers against using `InMemoryStore` in production HTTP environments.
- **`README.md`**: Added documentation clarifying that parallel vs sequential tool execution is fully controlled by the LLM natively.

### Why
Following an unbiased audit of the v0.1.0 codebase:
1. The global timeout via `asyncio.wait_for` previously skipped the final state save, causing state loss. By checkpointing *per iteration*, we get durable state for free even under timeouts, OOMs, or crashes.
2. Failing closed on corrupt JSON without clearing the key created a permanent poison pill for that session. Moving the broken data to a dead letter key allows the app to cleanly recover on the next request while preserving the broken state for debugging.

### What to check if something breaks
- **Symptom**: Unusually high Redis load.
  - **Where to look**: Per-iteration checkpointing increases Redis `SET` operations linearly with the number of agent turns. Redis easily handles millions of ops/sec, but if this is a bottleneck, consider moving to a batched save in v2.


## Deferred Work (v3 Roadmap)

### Full Reasoning Loop Streaming
Currently, the /stream endpoint (Phase 10) emits:
- 
easoning_step events: non-streaming, complete JSON objects emitted when tool calls start and when tool results arrive.
- 	oken events: streaming final LLM response, one delta per event.

Full loop streaming — streaming the LLM tokens *between* tool calls as the model reasons — is explicitly deferred.

**Why it was deferred:** When the LLM is mid-stream and decides to call a tool, the stream must be paused, the tool executed, and then a new stream started. This requires a stream state machine that tracks inish_reason: tool_calls mid-stream, buffers partial tool call deltas (because tool call arguments also arrive as streaming deltas), and then resumes. This is significantly more complex than final-answer streaming and was not validated as necessary before shipping a simpler version.

**What the symptom looks like when you need this:** Users complain that the UI freezes for several seconds during multi-step reasoning before anything appears. That is when full loop streaming becomes worth the complexity cost.



## Phase 8: Ray Actor Pool + FastAPI Serving

### What changed
- **gentvault/serve.py** [NEW]: Added AgentDeployment base class — a Ray Serve deployment that initializes RedisStore, LLMClient, and ToolRegistry natively on the remote worker process at startup, and reuses those hot connections for every subsequent request. Tools are loaded directly from the worker's Python environment and are never pickled or sent over the network.
- **gentvault/executors/ray.py** [DELETED]: Removed the flawed RayExecutor class. The Executor pattern tried to wrap and serialize local agent state to Ray tasks — an architectural anti-pattern that prevented tool execution and caused cloudpickle crashes.
- **gentvault/executors/__init__.py**: Removed RayExecutor from package exports.
- **gentvault/agent.py**: Removed all is_distributed branching. Agent is now a purely local construct. If a caller passes an executor with is_distributed=True, it raises ConfigurationError with a clear migration message. Simplified Agent.run() — the nested _run_with_timeout wrapper is gone; syncio.wait_for now wraps the executor.execute() call directly.
- **gentvault/_loop.py**: Removed 
un_agent_loop_distributed. The distributed entrypoint is now AgentDeployment.__call__ in serve.py, which calls 
un_agent_loop directly with its natively-held dependencies.
- **gentvault/__init__.py**: Dropped RayExecutor export; added AgentDeployment export.

### Why
The RayExecutor pattern — wrapping the agent loop in a @ray.remote task on every call — was architecturally unsound for three reasons:
1. Tools could not be executed on the Ray worker because Python closures cannot safely cross the cloudpickle boundary when they contain database connections, file handles, or other non-serializable state.
2. Every task established a new Redis TCP connection, adding 10-50ms per request in pure network overhead.
3. The worker did zero stateful work — it just reconstructed everything from primitives and destroyed it on return.

AgentDeployment solves all three: tools are registered natively on the worker, connections are established once at Actor startup, and the Actor persists between requests. Ray Serve handles load balancing, health checks, and replica scaling automatically.

### Breaking changes
RayExecutor has been removed from the public API. Any code using Agent(executor=RayExecutor(...)) will fail with ConfigurationError. Migration path: define a subclass of AgentDeployment, bind it with AgentDeployment.options(...).bind(...), and deploy it with serve.run().

### What to check if something breaks
- **Symptom**: ConfigurationError: RayExecutor is no longer supported
  - **Where to look**: The calling code is passing a RayExecutor to Agent(). Follow the migration path above.
- **Symptom**: ImportError: ray.serve is not available
  - **Where to look**: Ray Serve is not installed. Install with pip install agentvault[ray].
- **Symptom**: Local tests fail after this change
  - **Where to look**: Confirm 
un_agent_loop is imported at the top of gent.py (not inline). The old inline import inside _run_with_timeout was removed with that function.

### What was deliberately not changed
- AsyncLocalExecutor and the Executor ABC are unchanged. The local agent path is identical.
- 
un_agent_loop in _loop.py is unchanged. AgentDeployment calls it directly.
- All Phase 1–7 hardening (per-iteration checkpointing, dead-letter queue, exception hierarchy) is preserved and relied upon by the distributed path.


## Phase 9: MCP Tool Support

### What changed
- **gentvault/tools/mcp_client.py** [NEW]: Added `MCPToolProvider` implementing the `ToolProvider` ABC. Connects to any running MCP server via a persistent `httpx.AsyncClient` session. Calls `tools/list` (JSON-RPC) at Actor startup to discover available tools, then delegates execution to `tools/call` on each tool invocation.
- **gentvault/tools/registry.py**: Extended `ToolRegistry.__init__` to accept a `tool_providers` list. Provider tool definitions are fetched synchronously at construction time (via `asyncio.run`) and merged into the local tool map. A `_provider_map` dict routes execution for provider-owned tools back to their respective `ToolProvider.execute()` rather than to a local Python callable. Added `tool_names` property for logging.
- **gentvault/serve.py**: Added `tool_providers: list[ToolProvider] | None` parameter to `AgentDeployment.__init__`. Passed through to `ToolRegistry`.
- **gentvault/__init__.py**: Exported `MCPToolProvider` from the top-level package.

### Why
MCP (Model Context Protocol) is a standard JSON-RPC protocol for tool servers. By implementing the existing `ToolProvider` ABC, `MCPToolProvider` integrates with zero changes to the agent loop. The agent does not know or care whether a tool is a local Python function or a remote MCP call — the `ToolRegistry` dispatches transparently.

Using a persistent `httpx.AsyncClient` per MCP server (established once at Actor startup) avoids per-call TCP handshake overhead, exactly as `RedisStore` avoids per-request Redis reconnections.

Tool definitions from MCP servers are fetched at startup (not per-request) so the LLM always has an up-to-date schema without runtime latency.

### What to check if something breaks
- **Symptom**: `httpx.ConnectError` at AgentDeployment startup
  - **Where to look**: The MCP server URL is wrong or the server is not running. MCP servers are external dependencies — AgentVault does not start or manage them.
- **Symptom**: `ToolDefinitionError: Duplicate tool 'X'`
  - **Where to look**: Two MCP servers expose a tool with the same name, or a local `@tool` function has the same name as an MCP tool. Rename one.
- **Symptom**: MCP sentinel RuntimeError in logs
  - **Where to look**: `ToolRegistry._provider_map` routing failed. The tool name in `_provider_map` does not match the executing path. This is a bug in the registry — file an issue.

### What was deliberately not changed
- The agent loop (`_loop.py`) is completely unchanged. MCP tools appear identical to local tools from the loop's perspective.
- Local `@tool` function execution path in `ToolRegistry` is untouched.
- `ToolProvider` ABC in `registry.py` is unchanged — `MCPToolProvider` implements it as designed.


## Phase 10: Typed SSE Streaming + Voice Utility

### What changed
- **gentvault/llm/client.py**: Added `stream_chat()` alongside `chat()`. Yields raw text delta strings using `litellm.acompletion(stream=True)`. Emits a `__TOOL_CALLS__` sentinel string when `finish_reason == "tool_calls"` is detected mid-stream, signalling the caller (`serve.py`) to pause the stream and fall back to a non-streaming call to retrieve structured tool call arguments.
- **gentvault/serve.py**: Added two new methods to `AgentDeployment`:
  - `stream(request)` — returns a `StreamingResponse` (SSE). Emits `reasoning_step` events (complete JSON, non-streaming) for tool dispatch and results, and `token` events (one delta each) for the final LLM response. Ends with a `done` event.
  - `stream_tokens(session_id, input_text)` — an async generator yielding raw token strings without SSE encoding. The direct input for `sentence_chunks()`.
- **gentvault/voice.py** [NEW]: Added `sentence_chunks(token_stream)` — a pure Python async generator that buffers a token stream and yields complete, TTS-ready sentence strings. Zero external dependencies. Flushes on sentence boundary punctuation (`.`, `!`, `?`, `…`) and optionally on newlines.
- **gentvault/__init__.py**: Exported `sentence_chunks` from the top-level package.

### Why
**Streaming + tool calls:** The streaming path for tool-using agents requires special handling because `finish_reason: tool_calls` arrives mid-stream, before any tool call arguments are available. Tool call arguments come as streaming deltas themselves (fragmented JSON), which would require a complex parser. The chosen design emits the `__TOOL_CALLS__` sentinel, breaks out of the streaming loop, and issues a single non-streaming call to get the complete structured tool call objects. This is a deliberate simplicity trade-off: one extra LLM round-trip (non-streaming) when tools are invoked, in exchange for zero streaming-delta JSON parsing complexity.

**Sentence chunking:** LLM token streams emit word fragments, not complete utterances. Feeding raw tokens to TTS produces robotic, stuttered audio. The sentence chunker buffers tokens until it detects a sentence boundary (via regex on `.!?…`) before yielding — giving TTS the phonetic context it needs to render natural prosody.

**voice.py is dependency-free by design:** TTS providers (ElevenLabs, Cartesia, Google TTS, Azure Speech, etc.) all have different Python SDKs. AgentVault ships the adapter primitive (sentence chunking) and leaves the TTS SDK entirely to the developer. This avoids imposing a TTS dependency on every user who never needs voice.

### What to check if something breaks
- **Symptom**: Tool-using agents make two LLM calls instead of one during streaming
  - **This is expected.** When the LLM calls a tool mid-stream, one streaming call detects `tool_calls` and is discarded; a second non-streaming call retrieves the structured arguments. This is the intentional trade-off documented above.
- **Symptom**: `sentence_chunks()` yields very short fragments
  - **Where to look**: Adjust `min_chunk_length` parameter. Default is 5 characters. If your agent outputs many short sentences ("Ok. Done. Yes."), increase this value.
- **Symptom**: SSE stream hangs without emitting `done`
  - **Where to look**: The `max_iterations` cap was hit before the LLM produced a final (non-tool-call) response. The loop exits silently. Check `max_iterations` in your `AgentDeployment` config.

### What was deliberately not changed
- Full reasoning-loop streaming (streaming tokens *between* tool calls as the model reasons) is deferred to v3. See the "Deferred Work" section for the full rationale and symptom indicator.
- The non-streaming `__call__` handler in `AgentDeployment` is unchanged — it still runs the full agent loop via `run_agent_loop`.
- The agent loop (`_loop.py`) is unchanged.

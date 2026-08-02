# AgentVault — Changes

## 2026-08-02 — Post-Audit Hardening

- Added explicit JSON request validation, 422/403/409/504 response contracts, stable SSE
  error codes, request correlation IDs, authorization override hook, and configurable Redis
  key prefixes.
- Added Redis session revisions and optimistic transactions so stale replicas cannot silently
  overwrite newer conversation state. Serialization is now strict JSON and malformed
  timestamps follow the state-serialization error path.
- Added a bounded model-history window while retaining full persisted history, plus a
  pre-model checkpoint for the newest user turn.
- Added PEP 604 unions, ordinary unions, dictionaries, literals, typed enums, defaults, and
  explicit unsupported/unannotated type failures to tool schema generation.
- Replaced string-prefix tool success inference with a structured internal outcome.
- Added JSON-schema guidance before structured-output validation and retries.
- Removed the undeclared `nest_asyncio` behavior from synchronous wrappers; callers inside an
  event loop now receive a direct instruction to use `await`.
- Activated OpenTelemetry spans in the current context instead of only creating detached spans.
- Aligned orchestrator timeout, token/history limits, duplicate validation, retry checkpoints,
  and stable sub-agent session continuity with the single-agent path.
- Made external provider discovery asynchronous and one-time, removing blocking synchronous
  network calls from replica construction.
- Added MCP initialize/initialized negotiation, protocol/session headers, unique request IDs,
  tool pagination, structured results, execution-error handling, configurable headers, and
  session termination. The lightweight provider intentionally supports JSON responses only.
- Corrected pytest source/test discovery and made the complete `src` and `tests` trees
  Ruff-clean.
- Added a Python 3.11-3.13 GitHub Actions workflow for install, compile, Ruff, pytest, and
  wheel-build checks.
- Added focused hardening tests; 31 test functions pass through the available manual async
  runner in this environment.

Still pending: live Ray/Redis/LiteLLM integration, live MCP interoperability (including
Streamable HTTP SSE responses), application-specific authentication policy, strict Mypy,
package build smoke tests, and the first CI run.

## 2026-08-02 — Ray Serve Stabilization

- Added `AgentDeployment.deployment()` as a small Ray Serve builder. Subclasses remain
  normal Python classes for testing and are decorated only when building the application.
- Added `setup_tools()` and `setup_tool_providers()` worker hooks. Passing live tool or
  provider objects through `bind()` remains temporarily supported with a warning.
- Fixed the missing module-level `asyncio` import that prevented replica construction.
- Added async replica cleanup for the Redis store and external tool providers.
- Added `LLMClient.stream_events()` to reconstruct streamed tool-call deltas. Streaming
  now uses one provider request per reasoning iteration instead of a second fallback call.
- Made `session.messages` the canonical streaming history so tool calls/results are
  included in Redis checkpoints.
- Centralized assistant tool-call message construction and JSON argument serialization.
- Made `stream_tokens()` consume the same SSE reasoning loop instead of maintaining a
  separate sequential implementation.
- Added streaming timeout, error, max-iteration, and terminal `done` events.
- Replaced obsolete `RayExecutor` tests with focused deployment, streaming persistence,
  cleanup, and tool-delta normalization tests.
- Updated the README and MCP example to use worker-local Ray Serve deployment hooks.

The same-session locking and request-boundary items originally deferred here were completed
in the post-audit hardening section above. Live infrastructure verification remains pending.

## What Changed

### `src/agentvault/serve.py`
- **Added missing instance variables in `AgentDeployment.__init__`.** `_ensure_filler_bank()` referenced `self._filler_bank_initialized` and `self._filler_bank_lock` which were never defined. Any real request would raise `AttributeError`. Added:
  ```python
  self._filler_bank_initialized: bool = False
  self._filler_bank_lock: asyncio.Lock = asyncio.Lock()
  ```
- **Refactored tool execution in `_stream_raw` to use `asyncio.gather()`.** Previously, tools were executed sequentially in a `for` loop. The `StateManager.active_tool_count` counter in the Gatekeeper is designed to track concurrent tools and control `TOOL_PADDING` duration. Sequential execution means the counter never exceeds 1, making the concurrent tracking code permanently dead. Now: all `tool_call` SSE events are emitted first (so the Gatekeeper can enter `TOOL_PADDING` for all tools simultaneously), then all tools execute concurrently via `asyncio.gather()`, then `tool_result` events are emitted.

### `src/agentvault/tools/registry.py`
- **Added `import inspect`.**
- **Added `telemetry_pipe_factory: Callable[[], Any] | None = None` parameter to `ToolRegistry.__init__`.** Stored as `self._telemetry_pipe_factory`. Per spec §4.4, when a tool declares a `ctx_pipe` parameter and a factory is configured, the pipe is injected at call time via `inspect.signature()`. The injection is best-effort: if `inspect.signature()` raises (pathological callables), a warning is logged and the tool still runs without the pipe.
- **Moved filler bank build log inside the loop.** Previously a single summary log was emitted after all tools were processed. Now logs per tool with `tool_name` and `phrase_count` per spec §3.5, so individual generation failures are traceable in structured logs.

---

## Why

- `_filler_bank_initialized` and `_filler_bank_lock` not being defined is a straight `AttributeError` on the first request — production dead on arrival.
- Sequential tool execution is a semantic mismatch with the state machine design: the concurrent tool counter exists precisely to track overlapping tool calls and decide how long `TOOL_PADDING` runs. Without `asyncio.gather()`, the counter is always 0 or 1, and multi-tool filler phrase clubbing never fires.

---

## What to Check if Something Breaks

### `AttributeError: 'AgentDeployment' object has no attribute '_filler_bank_initialized'`
This was the pre-fix state. Confirm both attributes are set in `__init__` before the `logger.info` call.

### Tool results arrive out of order in the SSE stream
With `asyncio.gather()`, results are returned in submission order (not completion order). The `zip(llm_response.tool_calls, tool_results)` pairs them correctly. If you see mismatched tool IDs in `tool_result` events, check the `zip` pairing.

### Filler bank not built on first request
Check that `_ensure_filler_bank()` is being awaited at the top of both `__call__` and `_stream_raw`. The double-checked lock pattern prevents redundant builds under concurrent requests.

---

## What Was Deliberately Not Changed

- `filler_bank.py` — Generation logic and JSON parsing are correct.
- `stream_tokens()` — This older note is superseded by the 2026-08-02 Ray Serve
  stabilization above. It now consumes the same SSE reasoning loop, including concurrent
  tools, persistence, timeout, and error behavior.
- `voice.py` `sentence_chunks` — Left intact. The duplicate in `acoustic_gatekeeper/adapters/agentvault.py` is intentional to avoid making the Gatekeeper depend on AgentVault at runtime.

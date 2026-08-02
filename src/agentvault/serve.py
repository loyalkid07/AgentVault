"""Ray Serve deployment base class for production agent serving.

This module replaces the flawed ``RayExecutor`` pattern. Instead of trying to
serialize an ``Agent`` object across the network (which caused cloudpickle
failures), this module defines a persistent Ray Actor whose tools, LLM client,
and Redis connection are initialized natively on the remote worker process.

Usage
-----
1. Subclass ``AgentDeployment`` and return worker-local tools from ``setup_tools()``.
2. Build it with ``YourAgent.deployment(...).bind(...)``.
3. Run the resulting Ray Serve application.

Example::

    from agentvault.serve import AgentDeployment
    from agentvault.tools import tool

    @tool
    def search_web(query: str) -> str:
        \"\"\"Search the web for a query.\"\"\"
        return requests.get(f"https://api.search.com?q={query}").text

    class ResearcherAgent(AgentDeployment):
        def setup_tools(self):
            return [search_web]

    ResearcherDeployment = ResearcherAgent.deployment(
        num_replicas=4,
        ray_actor_options={"num_cpus": 0.5},
    )
    app = ResearcherDeployment.bind(
        redis_url="redis://localhost:6379/0",
        model="gpt-4o",
        system_prompt="You are a research assistant.",
    )

    serve.run(app, route_prefix="/researcher")

The only thing that crosses the Ray network boundary is a lightweight HTTP
request body (session_id + input_text as strings). The tools, Redis
connection, and LLM client are all initialized locally on the worker.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, AsyncGenerator, Callable

from agentvault._loop import run_agent_loop
from agentvault._types import (
    ToolCall,
    assistant_tool_call_message,
    bounded_llm_messages,
)
from agentvault.config import AgentConfig
from agentvault.errors import AgentVaultError, StateConflictError
from agentvault.llm.client import LLMClient
from agentvault.logging import get_logger
from agentvault.state.redis import RedisStore
from agentvault.tools.registry import ToolProvider, ToolRegistry

logger = get_logger(__name__)

try:
    from ray import serve
    from starlette.requests import Request
    from starlette.responses import JSONResponse, Response, StreamingResponse
    _SERVE_AVAILABLE = True
except ImportError:
    serve = Any  # type: ignore[assignment]
    Request = Any  # type: ignore[assignment]
    JSONResponse = Any  # type: ignore[assignment]
    Response = Any  # type: ignore[assignment]
    StreamingResponse = Any  # type: ignore[assignment]
    _SERVE_AVAILABLE = False


def _require_serve() -> None:
    if not _SERVE_AVAILABLE:
        raise ImportError(
            "Ray Serve is not installed. Install it with: pip install agentvault[ray]"
        )


class RequestValidationError(ValueError):
    """Raised when an HTTP request does not match the small agent request contract."""


async def _parse_agent_request(request: Request) -> tuple[str, str, dict[str, Any]]:
    try:
        body = await request.json()
    except Exception as e:
        raise RequestValidationError("Request body must be valid JSON") from e
    if not isinstance(body, dict):
        raise RequestValidationError("Request body must be a JSON object")

    session_id = body.get("session_id")
    input_text = body.get("input_text")
    metadata = body.get("metadata", {})
    if not isinstance(session_id, str) or not session_id.strip():
        raise RequestValidationError("'session_id' must be a non-empty string")
    if not isinstance(input_text, str) or not input_text.strip():
        raise RequestValidationError("'input_text' must be a non-empty string")
    if not isinstance(metadata, dict):
        raise RequestValidationError("'metadata' must be a JSON object")
    return session_id.strip(), input_text, metadata


def _error_response(code: str, message: str, status_code: int) -> Response:
    return JSONResponse(
        {"error": {"code": code, "message": message}},
        status_code=status_code,
    )


def _with_ray_cleanup(worker_class: type) -> type:
    """Add Ray's awaited async destructor without changing the testable base class."""

    async def _close_on_shutdown(self: Any) -> None:
        await self.close()

    return type(
        worker_class.__name__,
        (worker_class,),
        {
            "__module__": worker_class.__module__,
            "__qualname__": worker_class.__qualname__,
            "__del__": _close_on_shutdown,
        },
    )


class AgentDeployment:
    """Base class for a Ray Serve agent deployment.

    Subclass this to define a named agent type (e.g. ``ResearcherAgent``,
    ``CoderAgent``). Each instance of this class is a persistent Ray Actor
    that holds hot connections to Redis and the LLM, and a natively-loaded
    tool registry. No Python objects cross the network boundary.

    Parameters
    ----------
    redis_url : str
        Redis connection URL. A persistent TCP connection is established once
        when the Actor boots, and reused for all subsequent requests.
    model : str
        LiteLLM model string (e.g. ``"gpt-4o"``).
    system_prompt : str
        System-level instructions for the LLM.
    tools : list[Callable] | None
        Compatibility path for functions decorated with ``@tool``. New
        deployments should override ``setup_tools()`` so tools are created
        natively inside each worker process.
    max_iterations : int
        Hard cap on reasoning loop iterations per request.
    max_retries : int
        Number of verifier rejections before raising ``VerificationError``.
    temperature : float
        LLM sampling temperature.
    max_tokens : int | None
        Maximum tokens per LLM call.
    timeout : float
        Per-request timeout in seconds.
    """

    @classmethod
    def deployment(cls, **serve_options: Any) -> Any:
        """Create a Ray Serve deployment definition for this worker class.

        Keeping decoration in this small builder leaves the worker class easy to
        subclass and test while still using Ray Serve's standard ``bind`` API.
        """
        _require_serve()
        deployment = serve.deployment(_with_ray_cleanup(cls))
        return deployment.options(**serve_options) if serve_options else deployment

    def setup_tools(self) -> list[Callable]:
        """Return tools constructed inside this Ray replica."""
        return []

    def setup_tool_providers(self) -> list[ToolProvider]:
        """Return external providers constructed inside this Ray replica."""
        return []

    def __init__(
        self,
        redis_url: str,
        model: str,
        system_prompt: str,
        tools: list[Callable] | None = None,
        tool_providers: list[ToolProvider] | None = None,
        state_key_prefix: str = "agentvault:session:",
        max_iterations: int = 10,
        max_retries: int = 3,
        max_history_messages: int | None = 50,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        timeout: float = 120.0,
    ) -> None:
        _require_serve()

        # Establish hot connections once — reused for all requests routed
        # to this Actor. This is the core advantage over the old RayExecutor
        # Task pattern, which established a new connection on every request.
        self._closed = False
        self._state_store = RedisStore(url=redis_url, key_prefix=state_key_prefix)
        self._llm = LLMClient(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )

        async def _filler_llm(prompt: str) -> str:
            response = await self._llm.chat([{"role": "user", "content": prompt}])
            return response.content or ""

        # Local @tool functions + external ToolProviders (e.g. MCPToolProvider)
        # are merged into a single ToolRegistry. Neither crosses the network.
        worker_tools = list(self.setup_tools())
        worker_providers = list(self.setup_tool_providers())
        if tools:
            logger.warning(
                "Passing tool objects to AgentDeployment is retained for compatibility. "
                "Prefer setup_tools() so tools are constructed inside each Ray replica."
            )
            worker_tools.extend(tools)
        if tool_providers:
            logger.warning(
                "Passing provider objects to AgentDeployment is retained for compatibility. "
                "Prefer setup_tool_providers() for worker-local clients."
            )
            worker_providers.extend(tool_providers)

        self._tool_registry = ToolRegistry(
            worker_tools,
            tool_providers=worker_providers,
            filler_llm=_filler_llm
        )

        self._config = AgentConfig(
            name=self.__class__.__name__,
            model=model,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            max_iterations=max_iterations,
            max_retries=max_retries,
            max_history_messages=max_history_messages,
            timeout=timeout,
        )

        # Filler bank is built lazily on first request — not in __init__ because
        # __init__ runs in the Ray Actor context where asyncio.run() is forbidden.
        self._filler_bank_initialized: bool = False
        self._filler_bank_lock = asyncio.Lock()

        logger.info(
            f"AgentDeployment '{self.__class__.__name__}' initialized on worker. "
            f"model={model}, tools={self._tool_registry.tool_names}"
        )

    async def close(self) -> None:
        """Close resources owned by this replica exactly once."""
        if self._closed:
            return
        try:
            await self._tool_registry.aclose()
        finally:
            try:
                await self._state_store.close()
            finally:
                self._closed = True

    async def authorize_request(
        self,
        request: Request,
        session_id: str,
        metadata: dict[str, Any],
    ) -> bool:
        """Authorize a request; override in deployments that do not use an auth proxy."""
        return True

    async def _ensure_filler_bank(self) -> None:
        if self._filler_bank_initialized:
            return

        async with self._filler_bank_lock:
            if self._filler_bank_initialized:
                return
            await self._tool_registry.initialize()
            if self._tool_registry.has_tools:
                await self._tool_registry.build_filler_bank()
            self._filler_bank_initialized = True

    async def __call__(self, request: Request) -> Response:
        """Handle a non-streaming agent request.

        Expects a JSON body with ``session_id`` (str) and ``input_text`` (str).
        Returns a JSON body with ``response`` (str).
        """
        request_path = getattr(getattr(request, "url", None), "path", "")
        if request_path.rstrip("/").endswith("/stream"):
            return await self.stream(request)

        try:
            session_id, input_text, metadata = await _parse_agent_request(request)
        except RequestValidationError as e:
            return _error_response("invalid_request", str(e), 422)
        if not await self.authorize_request(request, session_id, metadata):
            return _error_response("forbidden", "Request is not authorized", 403)
        await self._ensure_filler_bank()

        async def _run() -> str | Any:
            return await run_agent_loop(
                session_id=session_id,
                metadata=metadata,
                input_text=input_text,
                agent_name=self._config.name,
                model=self._config.model,
                system_prompt=self._config.system_prompt,
                max_iterations=self._config.max_iterations,
                max_retries=self._config.max_retries,
                max_history_messages=self._config.max_history_messages,
                tool_schemas=self._tool_registry.schemas if self._tool_registry.has_tools else None,
                execute_tool_call=self._tool_registry.execute_tool_call,
                state_store=self._state_store,
                llm_chat=self._llm.chat,
                verifier=None,
                output_schema=None,
            )

        try:
            result = await asyncio.wait_for(_run(), timeout=self._config.timeout)
        except asyncio.TimeoutError:
            logger.warning("agent_request_timed_out", extra={"session_id": session_id})
            return _error_response(
                "timeout",
                f"Agent exceeded timeout of {self._config.timeout}s",
                504,
            )
        except StateConflictError:
            return _error_response(
                "session_conflict",
                "The session changed concurrently; reload it and retry the request",
                409,
            )
        except AgentVaultError:
            logger.exception("agent_request_failed")
            return _error_response("agent_error", "Agent request failed", 500)

        # Pydantic BaseModel responses are serialized to dict; strings are returned as-is.
        response_value = result.model_dump() if hasattr(result, "model_dump") else result
        return JSONResponse({"response": response_value})  # type: ignore

    async def _stream_raw(
        self,
        session_id: str,
        input_text: str,
        metadata: dict[str, Any]
    ) -> AsyncGenerator[bytes, None]:
        """Run the streaming loop with one timeout and a stable terminal protocol."""
        request_id = uuid.uuid4().hex
        try:
            async with asyncio.timeout(self._config.timeout):
                async for chunk in self._stream_raw_impl(session_id, input_text, metadata):
                    yield chunk
        except asyncio.CancelledError:
            logger.info("agent_stream_cancelled", extra={"request_id": request_id})
            raise
        except TimeoutError:
            data = json.dumps({
                "code": "timeout",
                "message": "Agent stream timed out",
                "retryable": True,
                "request_id": request_id,
            })
            yield f"event: error\ndata: {data}\n\n".encode()
        except StateConflictError:
            data = json.dumps({
                "code": "session_conflict",
                "message": "The session changed concurrently; reload it and retry",
                "retryable": True,
                "request_id": request_id,
            })
            yield f"event: error\ndata: {data}\n\n".encode()
        except Exception:
            logger.exception("agent_stream_failed")
            data = json.dumps({
                "code": "internal_error",
                "message": "Agent stream failed",
                "retryable": False,
                "request_id": request_id,
            })
            yield f"event: error\ndata: {data}\n\n".encode()

        data = json.dumps({"request_id": request_id})
        yield f"event: done\ndata: {data}\n\n".encode()

    async def _stream_raw_impl(
        self,
        session_id: str,
        input_text: str,
        metadata: dict[str, Any],
    ) -> AsyncGenerator[bytes, None]:
        """Inner SSE reasoning loop using one provider call per iteration."""
        await self._ensure_filler_bank()
        from agentvault._types import Session

        session = await self._state_store.get(session_id)
        if session is None:
            session = Session(session_id=session_id, metadata=metadata)
            session.add_message("system", self._config.system_prompt)
        else:
            session.metadata.update(metadata)
        session.add_user_message(input_text)

        if not session.messages or session.messages[0].get("role") != "system":
            session.messages.insert(
                0,
                {"role": "system", "content": self._config.system_prompt},
            )
        messages = session.messages
        await self._state_store.save(session)
        tool_schemas = self._tool_registry.schemas if self._tool_registry.has_tools else None

        for _iteration in range(self._config.max_iterations):
            collected_tokens: list[str] = []
            tool_calls: list[ToolCall] | None = None

            llm_messages = bounded_llm_messages(
                messages,
                self._config.max_history_messages,
            )
            async for event in self._llm.stream_events(llm_messages, tools=tool_schemas):
                if event.kind == "token" and event.delta:
                    collected_tokens.append(event.delta)
                    data = json.dumps({"delta": event.delta})
                    yield f"event: token\ndata: {data}\n\n".encode()
                elif event.kind == "tool_calls":
                    tool_calls = event.tool_calls or []

            if tool_calls:
                messages.append(
                    assistant_tool_call_message("".join(collected_tokens), tool_calls)
                )

                for tool_call in tool_calls:
                    filler = self._tool_registry.render_filler(
                        tool_call.name,
                        tool_call.arguments,
                    )
                    data = json.dumps({
                        "type": "tool_call",
                        "tool": tool_call.name,
                        "args": tool_call.arguments,
                        "filler": filler,
                    })
                    yield f"event: reasoning_step\ndata: {data}\n\n".encode()

                tool_results = await asyncio.gather(*[
                    self._tool_registry.execute_tool_call(
                        tool_call.id,
                        tool_call.name,
                        tool_call.arguments,
                    )
                    for tool_call in tool_calls
                ])

                for tool_call, tool_result in zip(tool_calls, tool_results):
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": tool_result.result,
                    })
                    data = json.dumps({
                        "type": "tool_result",
                        "tool": tool_call.name,
                        "result": tool_result.result[:500],
                    })
                    yield f"event: reasoning_step\ndata: {data}\n\n".encode()

                await self._state_store.save(session)
                continue

            session.add_assistant_message("".join(collected_tokens))
            await self._state_store.save(session)
            return

        await self._state_store.save(session)
        data = json.dumps({
            "code": "max_iterations",
            "message": "Agent reached max_iterations without a final response",
            "retryable": False,
        })
        yield f"event: error\ndata: {data}\n\n".encode()

    async def stream(self, request: Request) -> Response:
        """Handle a streaming agent request via Server-Sent Events (SSE).

        Emits two typed event streams on a single connection:

        1. ``reasoning_step`` events — non-streaming, emitted as a complete JSON
           object when each tool call is dispatched and when its result arrives.
           Web UIs can show a collapsible "Reasoning" panel; voice pipelines ignore these.

        2. ``token`` events — streaming final LLM response, one text delta per event.
           Voice pipelines pass these directly to ``sentence_chunks()``; web UIs
           stream them to the text area.

        3. ``done`` event — signals end of response.

        Expects a JSON body with ``session_id`` (str) and ``input_text`` (str).
        """
        try:
            session_id, input_text, metadata = await _parse_agent_request(request)
        except RequestValidationError as e:
            return _error_response("invalid_request", str(e), 422)
        if not await self.authorize_request(request, session_id, metadata):
            return _error_response("forbidden", "Request is not authorized", 403)

        return StreamingResponse(
            self._stream_raw(session_id, input_text, metadata),
            media_type="text/event-stream"
        )  # type: ignore

    async def stream_events(
        self,
        session_id: str,
        input_text: str,
        metadata: dict[str, Any] | None = None
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Consume the raw SSE stream and yield structured dictionary events."""
        metadata = metadata or {}
        current_event_type = None

        async for chunk in self._stream_raw(session_id, input_text, metadata):
            chunk_str = chunk.decode("utf-8")
            lines = chunk_str.split("\n")
            for line in lines:
                if line.startswith("event: "):
                    current_event_type = line[7:].strip()
                elif line.startswith("data: "):
                    data_str = line[6:].strip()
                    try:
                        parsed_data = json.loads(data_str)
                        if current_event_type:
                            yield {"type": current_event_type, "data": parsed_data}
                    except json.JSONDecodeError:
                        logger.warning(f"Malformed JSON in SSE stream: {data_str[:200]}")
                elif not line.strip():
                    current_event_type = None

    async def stream_tokens(
        self,
        session_id: str,
        input_text: str,
        metadata: dict[str, Any] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Yield raw token deltas directly, without SSE formatting.

        This is a convenience method for the ``sentence_chunks()`` voice utility.
        It returns the same token stream as the ``/stream`` endpoint's ``token``
        events, but as plain Python strings — no SSE encoding overhead.

        Usage::

            from agentvault.voice import sentence_chunks

            async for sentence in sentence_chunks(
                agent.stream_tokens(session_id, "Tell me about Redis.")
            ):
                audio = await tts.speak(sentence)

        Parameters
        ----------
        session_id : str
        input_text : str
        metadata : dict | None
        """
        async for event in self.stream_events(session_id, input_text, metadata):
            if event["type"] == "token":
                delta = event["data"].get("delta")
                if delta:
                    yield delta

"""Ray Serve deployment base class for production agent serving.

This module replaces the flawed ``RayExecutor`` pattern. Instead of trying to
serialize an ``Agent`` object across the network (which caused cloudpickle
failures), this module defines a persistent Ray Actor whose tools, LLM client,
and Redis connection are initialized natively on the remote worker process.

Usage
-----
1. Subclass ``AgentDeployment`` and register your tools in ``setup()``.
2. Bind the deployment with ``AgentDeployment.options(...).bind(...)``.
3. Mount it in a Ray Serve application.

Example::

    from agentvault.serve import AgentDeployment
    from agentvault.tools import tool

    @tool
    def search_web(query: str) -> str:
        \"\"\"Search the web for a query.\"\"\"
        return requests.get(f"https://api.search.com?q={query}").text

    # Define the agent type once
    ResearcherAgent = AgentDeployment.options(
        num_replicas=4,
        ray_actor_options={"num_cpus": 0.5},
    ).bind(
        redis_url="redis://localhost:6379/0",
        model="gpt-4o",
        system_prompt="You are a research assistant.",
        tools=[search_web],
    )

    # Mount in a Ray Serve app (in your serve_app.py)
    app = ResearcherAgent.bind()
    serve.run(app, route_prefix="/researcher")

The only thing that crosses the Ray network boundary is a lightweight HTTP
request body (session_id + input_text as strings). The tools, Redis
connection, and LLM client are all initialized locally on the worker.
"""

from __future__ import annotations

import json
from typing import Any, AsyncGenerator, Callable

from agentvault._loop import run_agent_loop
from agentvault.config import AgentConfig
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
    serve = None  # type: ignore[assignment]
    Request = None  # type: ignore[assignment]
    JSONResponse = None  # type: ignore[assignment]
    StreamingResponse = None  # type: ignore[assignment]
    _SERVE_AVAILABLE = False


def _require_serve() -> None:
    if not _SERVE_AVAILABLE:
        raise ImportError(
            "Ray Serve is not installed. Install it with: pip install agentvault[ray]"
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
        Functions decorated with ``@tool``. These are imported and loaded
        natively on the worker process — they are never serialized or sent
        over the Ray network.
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

    def __init__(
        self,
        redis_url: str,
        model: str,
        system_prompt: str,
        tools: list[Callable] | None = None,
        tool_providers: list[ToolProvider] | None = None,
        max_iterations: int = 10,
        max_retries: int = 3,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        timeout: float = 120.0,
    ) -> None:
        _require_serve()

        # Establish hot connections once — reused for all requests routed
        # to this Actor. This is the core advantage over the old RayExecutor
        # Task pattern, which established a new connection on every request.
        self._state_store = RedisStore(url=redis_url)
        self._llm = LLMClient(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )

        # Local @tool functions + external ToolProviders (e.g. MCPToolProvider)
        # are merged into a single ToolRegistry. Neither crosses the network.
        self._tool_registry = ToolRegistry(tools, tool_providers=tool_providers)

        self._config = AgentConfig(
            name=self.__class__.__name__,
            model=model,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            max_iterations=max_iterations,
            max_retries=max_retries,
            timeout=timeout,
        )

        logger.info(
            f"AgentDeployment '{self.__class__.__name__}' initialized on worker. "
            f"model={model}, tools={self._tool_registry.tool_names}"
        )

    async def __call__(self, request: Request) -> Response:
        """Handle a non-streaming agent request.

        Expects a JSON body with ``session_id`` (str) and ``input_text`` (str).
        Returns a JSON body with ``response`` (str).
        """
        body = await request.json()
        session_id: str = body["session_id"]
        input_text: str = body["input_text"]
        metadata: dict[str, Any] = body.get("metadata", {})

        import asyncio
        from agentvault.errors import AgentTimeoutError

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
                tool_schemas=self._tool_registry.schemas if self._tool_registry.has_tools else None,
                execute_tool_call=self._tool_registry.execute_tool_call,
                state_store=self._state_store,
                llm_chat=self._llm.chat,
                verifier=None,
                output_schema=None,
            )

        try:
            result = await asyncio.wait_for(_run(), timeout=self._config.timeout)
        except asyncio.TimeoutError as e:
            raise AgentTimeoutError(
                f"Agent '{self._config.name}' exceeded timeout of {self._config.timeout}s"
            ) from e

        # Pydantic BaseModel responses are serialized to dict; strings are returned as-is.
        response_value = result.model_dump() if hasattr(result, "model_dump") else result
        return JSONResponse({"response": response_value})

    async def stream(self, request: Request) -> StreamingResponse:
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
        from agentvault._types import Session

        body = await request.json()
        session_id: str = body["session_id"]
        input_text: str = body["input_text"]
        metadata: dict[str, Any] = body.get("metadata", {})

        # Mirror _loop.py's session init: add system message on first turn only.
        session = await self._state_store.get(session_id)
        if session is None:
            session = Session(session_id=session_id, metadata=metadata)
            session.add_message("system", self._config.system_prompt)
        session.add_user_message(input_text)

        async def _generate() -> AsyncGenerator[bytes, None]:
            """Inner SSE generator. Runs the reasoning loop with streaming final response."""
            messages = session.to_llm_messages(self._config.system_prompt)
            tool_schemas = self._tool_registry.schemas if self._tool_registry.has_tools else None

            for _iteration in range(self._config.max_iterations):
                # Collect streaming tokens. If a __TOOL_CALLS__ sentinel arrives,
                # fall back to a non-streaming call to get the full tool call objects.
                collected_tokens: list[str] = []
                hit_tool_calls = False

                async for delta in self._llm.stream_chat(messages, tools=tool_schemas):
                    if delta == "__TOOL_CALLS__":
                        hit_tool_calls = True
                        break
                    collected_tokens.append(delta)
                    yield (
                        f"event: token\n"
                        f"data: {json.dumps({'delta': delta})}\n\n"
                    ).encode()

                if hit_tool_calls:
                    # Non-streaming fallback to get structured tool call arguments.
                    llm_response = await self._llm.chat(messages, tools=tool_schemas)
                    if llm_response.tool_calls:
                        # Append the assistant message with its tool_calls metadata
                        # BEFORE appending tool results — required by OpenAI message format.
                        messages.append({
                            "role": "assistant",
                            "content": llm_response.content or "",
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": str(tc.arguments),
                                    },
                                }
                                for tc in llm_response.tool_calls
                            ],
                        })

                        for tc in llm_response.tool_calls:
                            yield (
                                f"event: reasoning_step\n"
                                f"data: {json.dumps({'type': 'tool_call', 'tool': tc.name, 'args': tc.arguments})}\n\n"
                            ).encode()

                            tool_result = await self._tool_registry.execute_tool_call(
                                tc.id, tc.name, tc.arguments
                            )
                            messages.append({
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": tool_result.result,
                            })

                            yield (
                                f"event: reasoning_step\n"
                                f"data: {json.dumps({'type': 'tool_result', 'tool': tc.name, 'result': tool_result.result[:500]})}\n\n"
                            ).encode()

                        await self._state_store.save(session)
                        continue

                # No tool calls — final response is the accumulated streaming tokens.
                session.add_assistant_message("".join(collected_tokens))
                await self._state_store.save(session)
                break

            yield b"event: done\ndata: {}\n\n"

        return StreamingResponse(_generate(), media_type="text/event-stream")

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
        from agentvault._types import Session

        # Mirror _loop.py's session init: add system message on first turn only.
        session = await self._state_store.get(session_id)
        if session is None:
            session = Session(session_id=session_id, metadata=metadata or {})
            session.add_message("system", self._config.system_prompt)
        session.add_user_message(input_text)
        messages = session.to_llm_messages(self._config.system_prompt)
        tool_schemas = self._tool_registry.schemas if self._tool_registry.has_tools else None

        for _ in range(self._config.max_iterations):
            collected: list[str] = []
            hit_tool_calls = False

            async for delta in self._llm.stream_chat(messages, tools=tool_schemas):
                if delta == "__TOOL_CALLS__":
                    hit_tool_calls = True
                    break
                collected.append(delta)
                yield delta

            if hit_tool_calls:
                llm_response = await self._llm.chat(messages, tools=tool_schemas)
                if llm_response.tool_calls:
                    # Append assistant message with tool_calls BEFORE tool results.
                    messages.append({
                        "role": "assistant",
                        "content": llm_response.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": str(tc.arguments),
                                },
                            }
                            for tc in llm_response.tool_calls
                        ],
                    })
                    for tc in llm_response.tool_calls:
                        tool_result = await self._tool_registry.execute_tool_call(
                            tc.id, tc.name, tc.arguments
                        )
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": tool_result.result,
                        })
                    await self._state_store.save(session)
                    continue

            session.add_assistant_message("".join(collected))
            await self._state_store.save(session)
            break
